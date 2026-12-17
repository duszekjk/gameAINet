"""Windows Play tab: shared inference worker, Win32 capture and input, safe takeover."""
import ctypes
import ctypes.wintypes as wt
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import statistics
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import ImageGrab
from pynput import keyboard, mouse

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "training" / "play.py"
user32 = ctypes.windll.user32 if sys.platform == "win32" else None
SW = 0x8000
if user32 is not None:
    user32.GetForegroundWindow.restype = wt.HWND
    user32.IsWindow.argtypes = [wt.HWND]
    user32.IsWindow.restype = wt.BOOL
    user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.GetWindowRect.restype = wt.BOOL
# INPUT must include the complete union for correct x64/ARM64 ABI size.
class _MouseInput(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

class _KeyboardInput(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

class _HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]

class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput)]

class _Input(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("value", _InputUnion)]

if user32 is not None:
    _input_api = ctypes.WinDLL("user32", use_last_error=True)
    _input_api.SendInput.argtypes = [wt.UINT, ctypes.POINTER(_Input), ctypes.c_int]
    _input_api.SendInput.restype = wt.UINT
    _input_api.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
    _input_api.MapVirtualKeyW.restype = wt.UINT

KEYEVENTF_KEYUP = 0x0002
MOUSE_FLAGS = {0: (0x0002, 0x0004), 1: (0x0008, 0x0010), 2: (0x0020, 0x0040)}
BUTTON_CODES = {"left": 0, "right": 1, "middle": 2}


def windows():
    if user32 is None:
        raise RuntimeError("Play requires Windows.")


def windows_list():
    windows()
    found = []
    cb_type = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        size = user32.GetWindowTextLengthW(hwnd)
        if size == 0:
            return True
        title = ctypes.create_unicode_buffer(size + 1)
        user32.GetWindowTextW(hwnd, title, size + 1)
        rect = wt.RECT()
        if user32.GetWindowRect(hwnd, ctypes.byref(rect)) and rect.right-rect.left > 200 and rect.bottom-rect.top > 200:
            found.append((int(hwnd), title.value))
        return True
    callback = cb_type(visit)
    user32.EnumWindows(callback, 0)
    return found


def rect_for(hwnd):
    windows()
    rect = wt.RECT()
    user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd) or not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("Game window closed or minimized.")
    origin = wt.POINT(rect.left, rect.top)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise RuntimeError("Cannot locate game client area.")
    return (origin.x, origin.y, origin.x + rect.right - rect.left, origin.y + rect.bottom - rect.top)


def focused(hwnd):
    return int(user32.GetForegroundWindow()) == int(hwnd)


def keycode(key):
    code = getattr(key, "vk", None)
    if isinstance(code, int):
        return code
    name = getattr(key, "name", "")
    specials = {"up":38,"down":40,"left":37,"right":39,"space":32,
                "enter":13,"esc":27,"shift":16,"ctrl":17,"alt":18,"tab":9}
    if name in specials:
        return specials[name]
    ch = getattr(key, "char", None)
    if isinstance(ch, str) and len(ch) == 1 and ch.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        return ord(ch.upper())
    return None


class PlayEngine:
    def __init__(self, events):
        self.events = events
        self.stop_event = threading.Event()
        self.takeover_event = threading.Event()
        self.thread = None
        self.worker = None
        self.keys = set()
        self.buttons = set()
        self.history = deque(maxlen=200)
        self.mouse_history = deque(maxlen=200)
        self.preroll = deque(maxlen=900)
        self.listeners = []
        self.last_mouse = None
        self.suppress_mouse_until = 0
        self.injected_until = 0
        self._correction_started = False
        self.correction = None
        self.frame_index = 0
        self.started = 0
        self.captured_frames = 0
        self.inference_requests = 0
        self.focus_waits = 0
        self.actions_applied = 0
        self.hwnd = None
        self.correction_root = None
        self.speed_session = None
        self.unlimited = False
        self.latencies = deque(maxlen=200)
        self.prediction_times = deque(maxlen=100)

    def start(self, hwnd, checkpoint, threshold, correction_root=None, speed_session=None, unlimited=False,
              speed_limit=0.0, recovery_wait=0.0, recovery_pulse=.5, key_mapping=None):
        windows()
        if self.thread and self.thread.is_alive():
            raise RuntimeError("Already running.")
        if not Path(checkpoint).is_file():
            raise ValueError("Select an existing .pt, .keras or .h5 model.")
        if speed_session and not (Path(speed_session) / "speed_region.json").is_file():
            raise ValueError("Selected speed session has no speed_region.json. Configure the speedometer first.")
        self.key_mapping = {int(k): int(v) for k,v in (key_mapping or {}).items()}
        self.hwnd = int(hwnd)
        rect_for(self.hwnd)
        self.correction_root = Path(correction_root) if correction_root else None
        self.speed_session = Path(speed_session) if speed_session else None
        self.unlimited = bool(unlimited)
        self.speed_limit = float(speed_limit)
        self.recovery_wait = float(recovery_wait)
        self.recovery_pulse = float(recovery_pulse)
        self.latencies.clear()
        self.prediction_times.clear()
        self.stop_event.clear()
        self.takeover_event.clear()
        self.keys.clear()
        self.buttons.clear()
        self.history.clear()
        self.mouse_history.clear()
        self.preroll.clear()
        self.correction = None
        self._correction_started = False
        self.injected_until = 0
        self.started = time.monotonic()
        self.captured_frames = 0
        self.inference_requests = 0
        self.focus_waits = 0
        self.thread = threading.Thread(target=self._run, args=(checkpoint, threshold), daemon=True)
        self.thread.start()

    def _emit(self, **data):
        self.events.put(data)

    def _human_input(self, source="unknown"):
        if not self.takeover_event.is_set() and time.monotonic() >= self.injected_until and focused(self.hwnd):
            self.takeover_event.set()
            self._emit(status=f"Human takeover ({source}) — AI inputs released.", stage="takeover")

    def _key_down(self, key):
        if getattr(key, "name", "") in ("f8", "f9", "f12") or key in (keyboard.Key.f8, keyboard.Key.f9, keyboard.Key.f12):
            return
        code = keycode(key)
        if code is not None and code not in (119, 120, 123):
            self._human_input(f"keyboard VK {code}")
            self._correction_event("key_down", keycode=code)

    def _key_up(self, key):
        if getattr(key, "name", "") in ("f8", "f9", "f12") or key in (keyboard.Key.f8, keyboard.Key.f9, keyboard.Key.f12):
            return
        code = keycode(key)
        if code is not None and code not in (119, 120, 123):
            self._correction_event("key_up", keycode=code)

    def _mouse_move(self, x, y):
        now = time.monotonic()
        old = self.last_mouse
        self.last_mouse = (x, y)
        if old is not None and now >= max(self.suppress_mouse_until, self.injected_until):
            dx, dy = x-old[0], y-old[1]
            if abs(dx)+abs(dy) >= 3:
                self._human_input(f"mouse movement {dx},{dy}")
                self._correction_event("mouse_move", x=x, y=y, raw_dx=dx, raw_dy=dy)

    def _mouse_click(self, x, y, button, pressed):
        if pressed:
            self._human_input(f"mouse button {button}")
        code = BUTTON_CODES.get(getattr(button, "name", ""))
        if code is not None:
            self._correction_event("mouse_down" if pressed else "mouse_up", button=code, x=x, y=y)

    def _correction_event(self, kind, **values):
        correction = self.correction
        if correction is not None:
            import csv
            row = {"t":time.monotonic()-correction["start"], "type":kind, **values}
            with correction["lock"]:
                correction["events"].writerow(row)
                correction["eventfile"].flush()

    def _listen(self):
        self.listeners = [
            keyboard.Listener(on_press=self._key_down, on_release=self._key_up,
                              win32_event_filter=lambda msg, data: not bool(data.flags & 0x10)),
            mouse.Listener(on_move=self._mouse_move, on_click=self._mouse_click,
                           win32_event_filter=lambda msg, data: not bool(data.flags & 0x01))]
        for listener in self.listeners:
            listener.start()

    def _send_key(self, code, down):
        if not 0 <= code <= 255:
            return
        scan = _input_api.MapVirtualKeyW(code, 4)
        flags = 0 if down else KEYEVENTF_KEYUP
        if scan:
            flags |= 0x0008
            if scan & 0xFF00 == 0xE000:
                flags |= 0x0001
        event = _Input()
        event.type = 1
        event.value.ki = _KeyboardInput(0 if scan else code, scan & 0xFF, flags, 0, 0)
        ctypes.set_last_error(0)
        accepted = _input_api.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))
        if accepted != 1:
            self._emit(error=f"SendInput rejected VK {code}, scan {scan:#x}, error {ctypes.get_last_error()}")
            return False
        return True

    def _send_button(self, code, down):
        if code not in MOUSE_FLAGS:
            return
        user32.mouse_event(MOUSE_FLAGS[code][0 if down else 1], 0, 0, 0, 0)

    def _release(self):
        for code in list(self.keys):
            self._send_key(code, False)
        for code in list(self.buttons):
            self._send_button(code, False)
        self.keys.clear()
        self.buttons.clear()

    def _execute(self, action, rect):
        if self.stop_event.is_set() or self.takeover_event.is_set() or not focused(self.hwnd):
            return False
        kind = action.get("kind")
        now = time.monotonic()
        if kind in ("key", "button"):
            code = int(action.get("code", -1))
            down = bool(action.get("down"))
            held = self.keys if kind == "key" else self.buttons
            if (code in held) == down:
                return False
            if kind == "key":
                if not self._send_key(code, down):
                    return False
            else:
                self._send_button(code, down)
            if down:
                held.add(code)
            else:
                held.discard(code)
            self.history.append((kind[0]+str(code), down, now))
            self.actions_applied += 1
            return True
        elif kind == "move":
            dx = max(-1., min(1., float(action.get("dx", 0))))
            dy = max(-1., min(1., float(action.get("dy", 0))))
            width = max(1, rect[2]-rect[0])
            height = max(1, rect[3]-rect[1])
            point = wt.POINT()
            user32.GetCursorPos(ctypes.byref(point))
            self.suppress_mouse_until = now + 0.15
            self.injected_until = now + 0.15
            user32.SetCursorPos(point.x + round(dx*width), point.y + round(dy*height))
            self.mouse_history.append((dx, dy, now))
            self.actions_applied += 1
            self._emit(mouse_delta=(dx, dy))
            return True

    def _start_correction(self):
        if not self.correction_root:
            self._emit(status="Human takeover; no correction destination configured.")
            return
        import csv
        from datetime import datetime, timezone
        from uuid import uuid4
        folder = self.correction_root / ("session_correction_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6])
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"frames").mkdir()
        start = self.preroll[0][0] if self.preroll else time.monotonic()
        ef = (folder/"events.csv").open("w", newline="", encoding="utf-8")
        ff = (folder/"frames.csv").open("w", newline="", encoding="utf-8")
        event_fields = ["t","type","keycode","autorepeat","flags","x","y","relative_x","relative_y","normalized_x","normalized_y","button","click_count","scroll_x","scroll_y","normalized_dx","normalized_dy","raw_dx","raw_dy","normalized_raw_dx","normalized_raw_dy"]
        frame_fields = ["t","index","file","width","height","source_width","source_height","buffer_width","buffer_height","held_keys","held_mouse_buttons"]
        ew = csv.DictWriter(ef, fieldnames=event_fields, extrasaction="ignore")
        fw = csv.DictWriter(ff, fieldnames=frame_fields)
        ew.writeheader()
        fw.writeheader()
        takeover = time.monotonic()
        (folder/"metadata.json").write_text(json.dumps({
            "format_version":2,"log_format":"csv","platform":"windows",
            "keycode_namespace":"windows_virtual_key","capture_area":"window",
            "clock":"python_monotonic","fps":5,"image_format":"jpg",
            "correction":{"takeover_at_seconds":takeover-start,
                          "context_only_until_seconds":takeover-start,
                          "recurrent_state_at_takeover":"zero"}
        },indent=2),encoding="utf-8")
        if self.speed_session and (self.speed_session / "speed_region.json").is_file():
            import shutil
            shutil.copyfile(self.speed_session / "speed_region.json", folder / "speed_region.json")
        self.correction = {"folder":folder,"start":start,"eventfile":ef,"framefile":ff,
                           "events":ew,"frames":fw,"lock":threading.Lock(),"index":0}
        for t, data, size in self.preroll:
            self._save_correction_frame(t, data, size)
        self._emit(status="Human takeover — recording: "+str(folder))

    def _save_correction_frame(self, t, data, size):
        c = self.correction
        if c is None:
            return
        with c["lock"]:
            i = c["index"]
            c["index"] += 1
            name = f"{i:06d}.jpg"
            (c["folder"]/"frames"/name).write_bytes(data)
            w, h = size
            c["frames"].writerow({"t":max(0,t-c["start"]),"index":i,"file":"frames/"+name,
                "width":w,"height":h,"source_width":w,"source_height":h,
                "buffer_width":w,"buffer_height":h,"held_keys":"[]","held_mouse_buttons":"[]"})
            c["framefile"].flush()

    def _run(self, checkpoint, threshold):
        path = None
        try:
            self.worker = subprocess.Popen(
                [sys.executable, "-u", str(WORKER), "--checkpoint", str(checkpoint),
                 "--key-threshold", str(threshold),
                 "--speed-limit", str(self.speed_limit),
                 "--recovery-wait", str(self.recovery_wait),
                 "--recovery-pulse", str(self.recovery_pulse)],
                cwd=str(ROOT/"training"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"},
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            threading.Thread(target=self._stderr, args=(self.worker,), daemon=True).start()
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                path = Path(tmp.name)
            first = self._read_worker_message("ready")
            if first.get("kind") != "ready":
                raise RuntimeError(str(first))
            self.injected_until = time.monotonic() + 2.0
            self.last_mouse = None
            self._listen()
            self._emit(status="Model ready. Focus the selected game window.", stage="ready")
            count = 0
            empty_since = None
            next_frame = time.monotonic()
            while not self.stop_event.is_set():
                if self.worker.poll() is not None:
                    raise RuntimeError("Inference worker exited.")
                now = time.monotonic()
                if now < next_frame:
                    self.stop_event.wait(min(.03, next_frame-now))
                    continue
                next_frame = now + (.2 if self.takeover_event.is_set() or not self.unlimited else 0)
                rect = rect_for(self.hwnd)
                if self.takeover_event.is_set():
                    self._release()
                    if self.correction is None and not self._correction_started:
                        self._correction_started = True
                        self._start_correction()
                capture_started = time.monotonic()
                # Capture even when AI is paused to preserve the human correction recording.
                try:
                    image = ImageGrab.grab(bbox=rect, all_screens=True).convert("RGB")
                except Exception as exc:
                    self._emit(status="Capture failed: "+str(exc))
                    continue
                from io import BytesIO
                buf = BytesIO()
                image.resize((960,540)).save(buf, format="JPEG", quality=75)
                data = buf.getvalue()
                self.captured_frames += 1
                if self.captured_frames == 1:
                    self._emit(status="Game capture active; checking focus.", stage="capturing")
                if self.takeover_event.is_set():
                    self._save_correction_frame(now, data, (960,540))
                    continue
                self.preroll.append((now, data, (960,540)))
                while self.preroll and now-self.preroll[0][0] > 180:
                    self.preroll.popleft()
                if not focused(self.hwnd):
                    self._release()
                    self.focus_waits += 1
                    if self.focus_waits == 1 or self.focus_waits % 25 == 0:
                        self._emit(status="Waiting for selected game window to receive focus ({} frames captured).".format(self.captured_frames), stage="focus")
                    continue
                image.save(path, format="JPEG", quality=80)
                point = wt.POINT()
                user32.GetCursorPos(ctypes.byref(point))
                x = (point.x-rect[0])/max(1,rect[2]-rect[0])
                y = (point.y-rect[1])/max(1,rect[3]-rect[1])
                request = {"speed_session":str(self.speed_session) if self.speed_session else "",
                    "image":str(path),"held_keys":sorted({next((src for src,dst in self.key_mapping.items() if dst == k), k) for k in self.keys}),
                    "held_buttons":sorted(self.buttons),"cursor":[x,y],
                    "history":[{"code":code,"down":down,"age":now-t}
                               for code,down,t in list(self.history)[-20:]],
                    "mouse_history":[{"dx":dx,"dy":dy,"age":now-t}
                                     for dx,dy,t in list(self.mouse_history)[-20:]]}
                self.inference_requests += 1
                if self.inference_requests == 1:
                    self._emit(status="Sending first frame to inference worker.", stage="inference")
                self.worker.stdin.write(json.dumps(request)+"\n")
                self.worker.stdin.flush()
                result = self._read_worker_message("prediction")
                if result.get("kind") == "error":
                    raise RuntimeError(result.get("message","Inference error"))
                if result.get("kind") == "prediction":
                    completed = time.monotonic()
                    latency = (completed - capture_started) * 1000
                    self.latencies.append(latency)
                    self.prediction_times.append(completed)
                    sample = sorted(self.latencies)
                    p95 = sample[min(len(sample)-1, int((len(sample)-1)*.95))]
                    recent = [t for t in self.prediction_times if completed-t <= 5]
                    actual_fps = (len(recent)-1) / max(.001, recent[-1]-recent[0]) if len(recent) > 1 else 0
                    count += 1
                    actions = result.get("actions", [])
                    for action in actions:
                        if action.get("kind") == "key":
                            action["code"] = self.key_mapping.get(int(action["code"]), int(action["code"]))
                    actions = [a for a in actions if a.get("kind") != "key" or int(a["code"]) >= 0]
                    keys = [a for a in actions if a.get("kind") in ("key", "button")]
                    self._emit(predictions=count, captured_frames=self.captured_frames,
                               latest_latency_ms=latency, mean_latency_ms=statistics.mean(self.latencies),
                               max_latency_ms=max(self.latencies), p95_latency_ms=p95,
                               actual_fps=actual_fps,
                               speed_kmh=result.get("speed_kmh"),
                               held_keys=sorted(self.keys), held_buttons=sorted(self.buttons),
                               planned_actions=actions[:12], predicted_actions=len(actions), predicted_keys=len(keys),
                               applied_actions=self.actions_applied,
                               status="AI inference active; actions may be empty or filtered by confidence.")
                    # Temporary Windows input-injection diagnostic: W for one second
                    # after five seconds of consecutive empty predictions.
                    if actions or self.takeover_event.is_set() or not focused(self.hwnd):
                        empty_since = None
                    elif empty_since is None:
                        empty_since = completed
                    elif completed - empty_since >= 5.0:
                        if self._execute({"kind": "key", "code": 87, "down": True}, rect):
                            self._emit(status="Diagnostic: SendInput accepted W down for one second",
                                       last_action="Diagnostic W down", applied_actions=self.actions_applied,
                                       held_keys=sorted(self.keys))
                            try:
                                deadline = time.monotonic() + 1.0
                                while not self.takeover_event.is_set() and focused(self.hwnd):
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0 or self.stop_event.wait(min(.05, remaining)):
                                        break
                            finally:
                                if 87 in self.keys:
                                    self._send_key(87, False)
                                    self.keys.discard(87)
                                    self.actions_applied += 1
                                    self.history.append(("k87", False, time.monotonic()))
                                self._emit(last_action="Diagnostic W up", applied_actions=self.actions_applied,
                                           held_keys=sorted(self.keys))
                        empty_since = completed
                    for action in sorted(actions,key=lambda a:a.get("delay",0)):
                        if self.takeover_event.is_set() or self.stop_event.is_set():
                            break
                        delay = max(0.,min(.2,float(action.get("delay",0))))
                        if delay:
                            self.stop_event.wait(delay)
                        if self._execute(action, rect):
                            self._emit(applied_actions=self.actions_applied,
                                       last_action="{} {} {}".format(action.get("kind"), action.get("code", ""),
                                                                    "down" if action.get("down") else "up"))
        except Exception as exc:
            self._emit(status="Play error: "+str(exc), stage="error")
        finally:
            self._release()
            for listener in self.listeners:
                listener.stop()
            self.listeners = []
            if self.worker is not None:
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.worker.kill()
                self.worker = None
            if self.correction is not None:
                self.correction["eventfile"].close()
                self.correction["framefile"].close()
                self.correction = None
            if path:
                path.unlink(missing_ok=True)
            self._emit(stopped=True, stage="stopped")

    def _read_worker_message(self, expected):
        while not self.stop_event.is_set():
            line = self.worker.stdout.readline()
            if not line:
                raise RuntimeError(f"Inference worker closed stdout while waiting for {expected}; exit code: {self.worker.poll()}")
            try:
                message = json.loads(line)
            except ValueError:
                if line.strip():
                    self._emit(error="Inference stdout: " + line.rstrip())
                continue
            if not isinstance(message, dict):
                self._emit(error="Unexpected inference message: " + line.rstrip())
                continue
            if message.get("kind") in (expected, "error"):
                return message
            self._emit(error="Inference diagnostic: " + line.rstrip())
        raise RuntimeError("Inference stopped")

    def _stderr(self, proc):
        for line in proc.stderr:
            self._emit(error=line.rstrip())

    def resume(self):
        if not self.thread or not self.thread.is_alive():
            raise RuntimeError("AI controller is not running")
        if not self.takeover_event.is_set():
            return
        self._release()
        if self.correction is not None:
            with self.correction["lock"]:
                self.correction["eventfile"].close()
                self.correction["framefile"].close()
            self.correction = None
        self._correction_started = False
        self.last_mouse = None
        self.injected_until = time.monotonic() + 2.0
        self.takeover_event.clear()
        self._emit(status="AI resumed after human correction", stage="playing")

    def stop(self):
        self.stop_event.set()
        self.takeover_event.set()
        self._release()
        if self.worker and self.worker.poll() is None:
            self.worker.terminate()


class PlayApp(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=12)
        self.events = queue.Queue()
        self.engine = PlayEngine(self.events)
        self.windows = []
        self.selected = tk.StringVar()
        self.checkpoint = tk.StringVar()
        self.correction = tk.StringVar()
        self.speed_session = tk.StringVar()
        self.threshold = tk.DoubleVar(value=.7)
        self.status = tk.StringVar(value="Select a game window and checkpoint.")
        self.predictions = tk.StringVar(value="Predictions: 0")
        self.speed_display = tk.StringVar(value="Speed: unknown")
        self.stage = tk.StringVar(value="Idle")
        self.action_stats = tk.StringVar(value="Predicted actions: 0 | keys: 0 | applied: 0")
        self.last_action = tk.StringVar(value="Last applied action: none")
        self.held_keys = tk.StringVar(value="Keys held: none")
        self.held_buttons = tk.StringVar(value="Mouse buttons: none")
        self.mouse_samples = deque(maxlen=80)
        self.hotkeys_down = set()
        self.hotkey_listener = keyboard.Listener(on_press=self._hotkey_press, on_release=self._hotkey_release)
        self.hotkey_listener.start()
        self._layout()
        self.after(100, self._poll)

    def _layout(self):
        ttk.Label(self, text="Game window").pack(anchor="w")
        line = ttk.Frame(self)
        line.pack(fill="x")
        self.combo = ttk.Combobox(line, textvariable=self.selected, state="readonly")
        self.combo.pack(side="left", fill="x", expand=True)
        ttk.Button(line, text="Refresh", command=self.refresh).pack(side="left")
        ttk.Label(self, text="Checkpoint (.pt)").pack(anchor="w", pady=(12,0))
        line = ttk.Frame(self)
        line.pack(fill="x")
        ttk.Entry(line, textvariable=self.checkpoint).pack(side="left", fill="x", expand=True)
        ttk.Button(line, text="Browse", command=self.browse_checkpoint).pack(side="left")
        ttk.Label(self, text="Human correction destination (optional)").pack(anchor="w", pady=(12,0))
        line = ttk.Frame(self)
        line.pack(fill="x")
        ttk.Entry(line, textvariable=self.correction).pack(side="left", fill="x", expand=True)
        ttk.Button(line, text="Browse", command=self.browse_correction).pack(side="left")
        ttk.Label(self, text="Speedometer session (optional, YOLO + MLP)").pack(anchor="w", pady=(12,0))
        speed_line = ttk.Frame(self)
        speed_line.pack(fill="x")
        ttk.Entry(speed_line, textvariable=self.speed_session).pack(side="left", fill="x", expand=True)
        ttk.Button(speed_line, text="Browse", command=self.browse_speed_session).pack(side="left")
        ttk.Label(self, text="Key confidence threshold").pack(anchor="w", pady=(12,0))
        ttk.Scale(self, variable=self.threshold, from_=0, to=1, orient="horizontal").pack(fill="x")
        ttk.Label(self, textvariable=self.status, wraplength=650).pack(anchor="w", pady=12)
        ttk.Label(self, textvariable=self.predictions).pack(anchor="w")
        ttk.Label(self, textvariable=self.speed_display).pack(anchor="w")
        ttk.Label(self, textvariable=self.stage).pack(anchor="w")
        ttk.Label(self, textvariable=self.action_stats).pack(anchor="w")
        ttk.Label(self, textvariable=self.last_action).pack(anchor="w")
        ttk.Label(self, textvariable=self.held_keys).pack(anchor="w")
        ttk.Label(self, textvariable=self.held_buttons).pack(anchor="w")
        ttk.Label(self, text="Scheduled actions").pack(anchor="w", pady=(8, 0))
        self.scheduled = tk.Listbox(self, height=6)
        self.scheduled.pack(fill="x")
        ttk.Label(self, text="Executed mouse movement — normalized dx / dy").pack(anchor="w", pady=(8, 0))
        self.mouse_chart = tk.Canvas(self, height=115, background="white")
        self.mouse_chart.pack(fill="x")
        line = ttk.Frame(self)
        line.pack(fill="x", pady=12)
        ttk.Button(line, text="Start Play (F9)", command=self.start).pack(side="left", padx=4)
        ttk.Button(line, text="Stop Play (F12)", command=self.engine.stop).pack(side="left", padx=4)
        ttk.Label(self, text="Physical keyboard or mouse input pauses AI and records a correction. "
                  "Stop always releases AI-held inputs. Emergency stop: F12.", wraplength=700).pack(anchor="w")
        self.refresh()
        self._suggest_checkpoint()

    def _draw_mouse(self):
        canvas = self.mouse_chart
        canvas.delete("all")
        width = max(canvas.winfo_width(), 320)
        mid = 57
        canvas.create_line(0, mid, width, mid, fill="#aaaaaa")
        if not self.mouse_samples:
            canvas.create_text(width // 2, mid - 15, text="No mouse movement sent yet", fill="#777777")
            return
        for index, field, color in ((0, 0, "#1675b9"), (1, 1, "#d46a25")):
            points = []
            for i, sample in enumerate(self.mouse_samples):
                points.extend((i * (width - 1) / max(1, len(self.mouse_samples) - 1), mid - sample[field] * 50))
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2)
        canvas.create_text(35, 10, text="dx", fill="#1675b9")
        canvas.create_text(75, 10, text="dy", fill="#d46a25")

    def _hotkey_press(self, key):
        if key not in (keyboard.Key.f9, keyboard.Key.f12) or key in self.hotkeys_down:
            return
        self.hotkeys_down.add(key)
        self.events.put({"shortcut": "start" if key == keyboard.Key.f9 else "stop"})

    def _hotkey_release(self, key):
        self.hotkeys_down.discard(key)

    def close(self):
        self.hotkey_listener.stop()

    def _suggest_checkpoint(self):
        if self.checkpoint.get():
            return
        for folder in (ROOT / "training", ROOT / "checkpoints"):
            for name in ("best.pt", "latest.pt"):
                candidate = folder / name
                if candidate.is_file():
                    self.checkpoint.set(str(candidate))
                    return

    def refresh(self):
        try:
            self.windows = windows_list()
            self.combo["values"] = [f"{title}  [HWND {hwnd}]" for hwnd,title in self.windows]
        except Exception as exc:
            self.status.set(str(exc))

    def browse_checkpoint(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch checkpoints","*.pt")])
        if path:
            self.checkpoint.set(path)

    def browse_correction(self):
        path = filedialog.askdirectory()
        if path:
            self.correction.set(path)

    def browse_speed_session(self):
        path = filedialog.askdirectory()
        if path:
            self.speed_session.set(path)

    def start(self):
        index = self.combo.current()
        if index < 0:
            messagebox.showerror("Play", "Select a game window.")
            return
        try:
            self.predictions.set("Predictions: 0")
            self.stage.set("Starting inference worker...")
            self.action_stats.set("Predicted actions: 0 | keys: 0 | applied: 0")
            self.last_action.set("Last applied action: none")
            self.engine.start(self.windows[index][0],self.checkpoint.get(),self.threshold.get(),
                              self.correction.get() or None, self.speed_session.get() or None)
        except Exception as exc:
            messagebox.showerror("Play",str(exc))

    def _poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event.get("shortcut") == "start":
                    if not (self.engine.thread and self.engine.thread.is_alive()):
                        self.start()
                elif event.get("shortcut") == "stop":
                    self.engine.stop()
                if "status" in event:
                    self.status.set(event["status"])
                if "predictions" in event:
                    self.predictions.set("Predictions: "+str(event["predictions"]))
                if "speed_kmh" in event:
                    speed = event["speed_kmh"]
                    self.speed_display.set("Speed: {:.0f} km/h".format(speed) if speed is not None else "Speed: unknown")
                if "stage" in event:
                    self.stage.set("Play stage: "+str(event["stage"]))
                if "predicted_actions" in event:
                    self.action_stats.set("Predicted actions: {} | keys: {} | applied: {}".format(
                        event["predicted_actions"], event["predicted_keys"], event["applied_actions"]))
                if "applied_actions" in event and "predicted_actions" not in event:
                    self.action_stats.set(self.action_stats.get().split(" | applied:")[0] +
                                          " | applied: " + str(event["applied_actions"]))
                if "last_action" in event:
                    self.last_action.set("Last applied action: " + event["last_action"])
                if "held_keys" in event:
                    self.held_keys.set("Keys held: " + (", ".join(map(str, event["held_keys"])) or "none"))
                    self.held_buttons.set("Mouse buttons: " + (", ".join(map(str, event["held_buttons"])) or "none"))
                if "planned_actions" in event:
                    self.scheduled.delete(0, "end")
                    for action in event["planned_actions"]:
                        self.scheduled.insert("end", "{}  {}".format(action.get("kind"), action))
                if "mouse_delta" in event:
                    self.mouse_samples.append(event["mouse_delta"])
                    self._draw_mouse()
                if "error" in event:
                    self.status.set(event["error"])
        except queue.Empty:
            pass
        self.after(100,self._poll)


if __name__ == "__main__":
    root = tk.Tk()
    root.title("GameAINet — Play (Windows)")
    root.geometry("850x500")
    PlayApp(root).pack(fill="both",expand=True)
    root.mainloop()
