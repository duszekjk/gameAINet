"""Windows/Linux screen and input recording compatible with GameAINet's macOS sessions.

No YOLO inference is required for recording. Run from a terminal:
    python windows_record.py --list-sources
    python windows_record.py --source 1 --fps 10 --output recordings
    python windows_record.py --source 1 --seconds 60 --output recordings
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import ctypes
import ctypes.wintypes as wt

def window_source(hwnd):
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Window recording requires Windows.")
    user32 = ctypes.windll.user32
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        raise RuntimeError("Selected game window is unavailable or minimized.")
    rect = wt.RECT()
    user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("Cannot read selected window client bounds.")
    origin = wt.POINT(rect.left, rect.top)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise RuntimeError("Cannot locate selected window client area.")
    rect.right += origin.x - rect.left
    rect.bottom += origin.y - rect.top
    rect.left, rect.top = origin.x, origin.y
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 16 or height < 16:
        raise RuntimeError("Selected game window is too small.")
    return {"left":rect.left, "top":rect.top, "width":width, "height":height}

print("Recorder boot: importing MSS", flush=True)
from mss import mss
print("Recorder boot: importing Pillow", flush=True)
from PIL import Image
print("Recorder boot: importing pynput", flush=True)
from pynput import keyboard, mouse
print("Recorder boot: imports completed", flush=True)

EVENT_COLUMNS = (
    "t", "type", "keycode", "autorepeat", "flags", "x", "y",
    "relative_x", "relative_y", "normalized_x", "normalized_y",
    "button", "click_count", "scroll_x", "scroll_y",
    "normalized_dx", "normalized_dy", "raw_dx", "raw_dy",
    "normalized_raw_dx", "normalized_raw_dy",
)
FRAME_COLUMNS = (
    "t", "index", "file", "width", "height", "source_width",
    "source_height", "buffer_width", "buffer_height",
    "held_keys", "held_mouse_buttons",
)
# Windows virtual-key codes, used as stable physical-key identifiers within
# Windows recordings. Do not mix with macOS CGKeyCodes without remapping.
SPECIAL_KEYS = {
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "space": 0x20, "enter": 0x0D, "esc": 0x1B,
    "shift": 0x10, "shift_l": 0xA0, "shift_r": 0xA1,
    "ctrl": 0x11, "ctrl_l": 0xA2, "ctrl_r": 0xA3,
    "alt": 0x12, "alt_l": 0xA4, "alt_r": 0xA5,
    "tab": 0x09, "backspace": 0x08,
}
BUTTONS = {"left": 0, "right": 1, "middle": 2, "x1": 3, "x2": 4}


def keycode(key):
    """Return a Windows VK or None. Keyboard recording is Windows-only."""
    vk = getattr(key, "vk", None)
    if isinstance(vk, int) and 0 <= vk <= 255:
        return vk
    name = getattr(key, "name", None)
    if name in SPECIAL_KEYS:
        return SPECIAL_KEYS[name]
    char = getattr(key, "char", None)
    if isinstance(char, str) and len(char) == 1:
        ch = char.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)
    return None


def relative(t, start):
    return max(0.0, t - start)


def source_at(sources, index):
    if index < 1 or index >= len(sources):
        raise ValueError(f"Display {index} unavailable (choose 1-{len(sources)-1})")
    return sources[index]


class Session:
    def __init__(self, base: Path, source: dict, fps: float, output_size, encoding: str,
                 quality: int, keyboard_enabled: bool, mouse_enabled: bool,
                 mode: str = "screenshots", yolo_weights: str = "yolo11n.pt",
                 capture_area: str = "display",
                 confidence: float = 0.25,
                 mouse_movement_enabled: bool = True,
                 mouse_buttons_enabled: bool = True,
                 scroll_enabled: bool = True):
        self.base = base
        self.source = dict(source)
        self.fps = fps
        self.output_size = output_size
        self.encoding = encoding
        self.quality = quality
        self.keyboard_enabled = keyboard_enabled
        self.mouse_enabled = mouse_enabled
        self.mouse_movement_enabled = mouse_movement_enabled
        self.mouse_buttons_enabled = mouse_buttons_enabled
        self.scroll_enabled = scroll_enabled
        self.start = time.monotonic()
        self.lock = threading.RLock()
        self.held_keys: set[int] = set()
        self.held_buttons: set[int] = set()
        self.last_mouse = None
        self.mouse_pending = [0.0, 0.0]
        self.last_mouse_event = self.start
        self.frames_count = 0
        self.events_count = 0
        self.event_counts = {}
        self.image_bytes = 0
        self.closed = False
        self.mode = mode
        self.yolo_weights = yolo_weights
        self.confidence = confidence
        self.detections_file = None
        self.detections_count = 0
        self.key_listener = None
        self.mouse_listener = None
        self.base.mkdir(parents=True, exist_ok=False)
        if self.mode != "yolo":
            (self.base / "frames").mkdir()
        metadata = {
            "format_version": 2, "log_format": "csv",
            "resize_mode": "stretch",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "clock": "python_monotonic",
            "platform": "windows", "keycode_namespace": "windows_virtual_key",
            "capture_target": f"Display {source['left']},{source['top']}",
            "capture_area": capture_area, "source_rect": {
                "x": source["left"], "y": source["top"],
                "width": source["width"], "height": source["height"]},
            "output_width": output_size[0] if output_size else source["width"],
            "output_height": output_size[1] if output_size else source["height"],
            "fps": fps, "image_format": encoding,
            "recording_mode": mode,
            "detections": {"enabled": mode in ("yolo", "both"),
                           "file": "detections.jsonl" if mode in ("yolo", "both") else None,
                           "weights": yolo_weights if mode in ("yolo", "both") else None,
                           "confidence": confidence},
            "recording_configuration": {
                "keyboard": keyboard_enabled, "mouse_movement": mouse_enabled and mouse_movement_enabled,
                "mouse_buttons": mouse_enabled and mouse_buttons_enabled,
                "scroll": mouse_enabled and scroll_enabled},
        }
        (self.base / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.event_file = (self.base / "events.csv").open("w", newline="", encoding="utf-8")
        self.frame_file = (self.base / "frames.csv").open("w", newline="", encoding="utf-8")
        self.event_writer = csv.DictWriter(self.event_file, fieldnames=EVENT_COLUMNS)
        self.frame_writer = csv.DictWriter(self.frame_file, fieldnames=FRAME_COLUMNS)
        self.event_writer.writeheader()
        self.frame_writer.writeheader()
        if mode in ("yolo", "both"):
            self.detections_file = (self.base / "detections.jsonl").open("w", encoding="utf-8")

    def point(self, x, y):
        left, top = self.source["left"], self.source["top"]
        width, height = self.source["width"], self.source["height"]
        return {
            "x": x, "y": y, "relative_x": x-left, "relative_y": y-top,
            "normalized_x": (x-left)/width, "normalized_y": (y-top)/height,
        }

    def event(self, kind, timestamp=None, **fields):
        with self.lock:
            if self.closed:
                return
            self.event_writer.writerow({"t": relative(time.monotonic() if timestamp is None else timestamp, self.start),
                                        "type": kind, **fields})
            self.events_count += 1
            self.event_counts[kind] = self.event_counts.get(kind, 0) + 1

    def on_press(self, key):
        code = keycode(key)
        if code is None or code in (119, 120, 123):
            return
        with self.lock:
            if code in self.held_keys:
                return
            self.held_keys.add(code)
            self.event("key_down", keycode=code, autorepeat=0)

    def on_release(self, key):
        code = keycode(key)
        if code is None or code in (119, 120, 123):
            return
        with self.lock:
            self.held_keys.discard(code)
            self.event("key_up", keycode=code, autorepeat=0)

    def on_move(self, x, y):
        if not self.mouse_movement_enabled:
            return
        now = time.monotonic()
        with self.lock:
            if self.last_mouse is not None:
                self.mouse_pending[0] += x - self.last_mouse[0]
                self.mouse_pending[1] += y - self.last_mouse[1]
            self.last_mouse = (x, y)
            if now - self.last_mouse_event >= 0.1:
                self.flush_mouse(now)

    def flush_mouse(self, timestamp=None):
        with self.lock:
            if self.last_mouse is None:
                return
            dx, dy = self.mouse_pending
            if dx == 0 and dy == 0:
                return
            now = time.monotonic() if timestamp is None else timestamp
            self.event("mouse_move", timestamp=now, **self.point(*self.last_mouse),
                       normalized_dx=dx/self.source["width"],
                       normalized_dy=dy/self.source["height"],
                       raw_dx=dx, raw_dy=dy,
                       normalized_raw_dx=dx/self.source["width"],
                       normalized_raw_dy=dy/self.source["height"])
            self.mouse_pending = [0.0, 0.0]
            self.last_mouse_event = now

    def on_click(self, x, y, button, pressed):
        if not self.mouse_buttons_enabled:
            return
        index = BUTTONS.get(getattr(button, "name", ""))
        if index is None:
            return
        with self.lock:
            if pressed:
                self.held_buttons.add(index)
            else:
                self.held_buttons.discard(index)
            self.event("mouse_down" if pressed else "mouse_up",
                       button=index, click_count=1, **self.point(x, y))

    def on_scroll(self, x, y, dx, dy):
        if not self.scroll_enabled:
            return
        self.event("scroll", scroll_x=dx, scroll_y=dy, **self.point(x, y))

    def start_input(self):
        try:
            if self.keyboard_enabled:
                self.key_listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
                self.key_listener.start()
            if self.mouse_enabled:
                self.mouse_listener = mouse.Listener(on_move=self.on_move, on_click=self.on_click,
                                                     on_scroll=self.on_scroll)
                self.mouse_listener.start()
        except Exception:
            self.stop_input()
            raise

    def stop_input(self):
        for listener in (self.key_listener, self.mouse_listener):
            if listener is not None:
                listener.stop()
                listener.join(timeout=2)

    def save_frame(self, frame: Image.Image, captured_at: float):
        with self.lock:
            if self.closed:
                return
            if self.output_size:
                frame = frame.resize(self.output_size, Image.Resampling.BILINEAR)
            filename = f"{self.frames_count:06d}.{self.encoding}"
            params = {"quality": self.quality} if self.encoding == "jpeg" else {}
            if self.mode != "yolo":
                target = self.base / "frames" / filename
                frame.save(target, format="JPEG" if self.encoding == "jpeg" else "PNG", **params)
                self.image_bytes += target.stat().st_size
            self.frame_writer.writerow({
                "t": relative(captured_at, self.start),
                "index": self.frames_count,
                "file": "frames/" + filename if self.mode != "yolo" else "",
                "width": frame.width, "height": frame.height,
                "source_width": self.source["width"], "source_height": self.source["height"],
                "buffer_width": self.source["width"], "buffer_height": self.source["height"],
                "held_keys": ";".join(map(str, sorted(self.held_keys))),
                "held_mouse_buttons": ";".join(map(str, sorted(self.held_buttons))),
            })
            self.frame_file.flush()
            self.frames_count += 1
            return self.frames_count - 1

    def save_detections(self, index, detections, captured_at, width, height):
        if self.detections_file is None:
            return
        with self.lock:
            self.detections_file.write(json.dumps({
                "index": index, "t": relative(captured_at, self.start),
                "width": width, "height": height,
                "detections": detections,
            }, separators=(",", ":")) + "\n")
            self.detections_count += 1

    def close(self):
        self.stop_input()
        with self.lock:
            if self.closed:
                return
            self.flush_mouse()
            self.closed = True
            self.event_file.close()
            self.frame_file.close()
            if self.detections_file is not None:
                self.detections_file.close()


class DetectionModel:
    """Lazy model load; screenshot-only recording has no YOLO dependency."""
    def __init__(self, weights, confidence):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.confidence = confidence

    def detect(self, frame):
        result = self.model.predict(frame, verbose=False, conf=self.confidence)[0]
        rows = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                rows.append({
                    "class_id": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                })
        return rows


def center_region(source, fraction, ratio):
    fraction = min(1., max(.1, fraction))
    try:
        numerator, denominator = map(float, ratio.split(":"))
        aspect = numerator / denominator
    except (ValueError, ZeroDivisionError):
        aspect = 16 / 9
    width = min(source["width"], source["height"] * aspect) * fraction
    height = width / aspect
    width, height = max(1, round(width)), max(1, round(height))
    return {"left": source["left"] + (source["width"] - width) // 2,
            "top": source["top"] + (source["height"] - height) // 2,
            "width": width, "height": height}


def record(args):
    print("Initializing screen capture", flush=True)
    with mss() as screen:
        print("Screen capture initialized", flush=True)
        if args.list_sources:
            for index, source in enumerate(screen.monitors[1:], 1):
                print(f"{index}: {source['width']}x{source['height']} at ({source['left']}, {source['top']})")
            return
        print("Resolving capture source", flush=True)
        source = window_source(args.window) if args.window else source_at(screen.monitors, args.source)
        if args.center_fraction:
            source = center_region(source, args.center_fraction, args.center_ratio)
        output_size = tuple(args.size) if args.size else None
        root = Path(args.output).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        session_name = "session_" + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ") + "_" + uuid.uuid4().hex[:6]
        print("Preparing recording session", flush=True)
        detector = DetectionModel(args.yolo, args.confidence) if args.mode in ("yolo", "both") else None
        session = Session(root / session_name, source, args.fps, output_size, args.format,
                          args.quality, not args.no_keyboard, not args.no_mouse,
                          mode=args.mode, yolo_weights=args.yolo, confidence=args.confidence,
                          capture_area="center" if args.center_fraction else ("window" if args.window else "display"),
                          mouse_movement_enabled=not args.no_mouse_movement,
                          mouse_buttons_enabled=not args.no_mouse_buttons,
                          scroll_enabled=not args.no_scroll)
        print(f"Capture bounds: {source}", flush=True)
        print(f"Recording display {args.source} into {session.base}; Ctrl+C to stop.")
        audio = None
        next_frame = time.monotonic()
        try:
            if args.audio:
                from windows_audio import LoopbackRecorder
                audio = LoopbackRecorder(session.base, session.start)
                audio.start()
            print("Starting input listeners", flush=True)
            session.start_input()
            print("Input listeners started; capturing first frame", flush=True)
            while args.seconds == 0 or time.monotonic() - session.start < args.seconds:
                if args.stop_file and Path(args.stop_file).is_file():
                    break
                wait = next_frame - time.monotonic()
                if wait > 0:
                    time.sleep(min(wait, 0.02))
                    continue
                if args.window:
                    source = window_source(args.window)
                    session.source = dict(source)
                shot = screen.grab(source)
                timestamp = time.monotonic()
                frame = Image.frombytes("RGB", shot.size, shot.rgb)
                index = session.save_frame(frame, timestamp)
                if detector is not None:
                    # Run detection on the same captured image. Preserve its frame
                    # index and timestamp for exact alignment with input logs.
                    inference_frame = frame.resize(output_size, Image.Resampling.BILINEAR) if output_size else frame
                    session.save_detections(index, detector.detect(inference_frame), timestamp,
                                            inference_frame.width, inference_frame.height)
                next_frame = max(next_frame + 1.0 / args.fps, time.monotonic())
                if session.frames_count == 1 or session.frames_count % max(1, round(args.fps)) == 0:
                    print(f"Frames: {session.frames_count} | Events: {session.events_count}", flush=True)
                    with session.lock:
                        stats = {"kind": "recording_stats", "frames": session.frames_count, "events": session.events_count, "elapsed": time.monotonic() - session.start, "bytes": session.image_bytes, "counts": dict(session.event_counts)}
                    print(json.dumps(stats), flush=True)
        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            try:
                if audio is not None:
                    audio.close()
            finally:
                session.close()
        print(f"Saved {session.frames_count} frames and {session.events_count} events to {session.base}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record Windows GameAINet sessions for the shared trainer")
    parser.add_argument("--list-sources", action="store_true", help="List available displays")
    parser.add_argument("--source", type=int, default=1, help="1-based display number")
    parser.add_argument("--window", type=int, help="Game window HWND")
    parser.add_argument("--output", default="recordings", help="Destination containing session folders")
    parser.add_argument("--seconds", type=float, default=0, help="0 means record until Ctrl+C")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--mode", choices=("screenshots", "yolo", "both"),
                        default="screenshots", help="Recording output streams")
    parser.add_argument("--yolo", default="yolo11n.pt", help="YOLO weights for yolo/both modes")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--format", choices=("jpeg", "png"), default="jpeg")
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--no-keyboard", action="store_true")
    parser.add_argument("--no-mouse", action="store_true")
    parser.add_argument("--no-mouse-movement", action="store_true")
    parser.add_argument("--no-mouse-buttons", action="store_true")
    parser.add_argument("--no-scroll", action="store_true")
    parser.add_argument("--center-fraction", type=float, default=0.0)
    parser.add_argument("--center-ratio", default="16:9")
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--audio", action="store_true", help="Record default Windows output via WASAPI loopback")
    args = parser.parse_args(argv)
    if not math.isfinite(args.center_fraction) or not 0 <= args.center_fraction <= 1:
        parser.error("--center-fraction must be between 0 and 1")
    if args.fps <= 0 or not math.isfinite(args.fps) or args.fps > 120:
        parser.error("--fps must be between 0 and 120")
    if args.seconds < 0 or not math.isfinite(args.seconds):
        parser.error("--seconds must be nonnegative and finite")
    if args.size and (args.size[0] < 16 or args.size[1] < 16):
        parser.error("--size must be at least 16x16")
    if not math.isfinite(args.confidence) or not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0,1]")
    if args.quality < 1 or args.quality > 100:
        parser.error("--quality must be in 1..100")
    record(args)


if __name__ == "__main__":
    main()
