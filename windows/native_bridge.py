"""JSON-lines bridge between the native WinUI application and Windows Python workers.

Only this process owns recording/training/play processes and global hotkeys.  All
stdout is a sequence of JSON objects; raw worker output is forwarded as events.
"""
import json
import math
import csv
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import tempfile
from uuid import uuid4
from pathlib import Path

from mss import mss
from pynput import keyboard
from play_ui import PlayEngine, windows_list

ROOT = Path(__file__).resolve().parents[1]
RECORD_SCRIPT = ROOT / "education" / "racing-ai" / "windows_record.py"
TRAIN_SCRIPTS = {
    "advanced": ROOT / "training" / "train.py",
    "simple": ROOT / "training" / "simple_vision.py",
    "mlp": ROOT / "training" / "mlp_pipeline.py",
}
ALLOWED = {
    "advanced": set("""epochs batch lr sequence fusion-width action-width summary-width backbone
    mouse loss action-loss-scale mouse-loss-scale state-clip future-diversity-weight
    future-diversity-threshold future-diversity-pixels current-frame-dropout
    control-history-dropout brightness contrast saturation sharpness hue
    training-cache-gib validation-cache-gib prefetch-steps prefetch-workers
    profile-steps video-streams tbptt-frames video-fps video-aspect-width
    video-aspect-height epochsignal-url epochsignal-project epochsignal-version
    keys init-checkpoint init-mode quality-metric quality-target""".split()),
    "simple": set("backbone epochs batch lr keys balance-top init-checkpoint".split()),
    "mlp": set("detector confidence weights keys epochs batch lr hidden dropout workers detect-batch init-checkpoint".split()),
}
FLAGS = {
    "advanced": set("resume pretrained future-frames color-augmentation no-disk-image-cache".split()),
    "simple": set("resume pretrained freeze balance single-action force-key".split()),
    "mlp": set("resume force single-action force-key".split()),
}
CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


class NativeBridge:
    def __init__(self):
        self.outgoing = queue.Queue()
        self.play_events = queue.Queue()
        self.engine = PlayEngine(self.play_events)
        self.recording = None
        self.training = None
        self.analysis = None
        self.utility = None
        self.record_stop_file = None
        self.temporary_previews = []
        self.last_record = None
        self.last_play = None
        self.last_keys = set()
        self.alive = True
        threading.Thread(target=self._writer, daemon=True).start()
        threading.Thread(target=self._play_events, daemon=True).start()
        self.hotkeys = keyboard.Listener(on_press=self._hotkey_down, on_release=self._hotkey_up)
        self.hotkeys.start()

    def emit(self, topic, **data):
        self.outgoing.put({"type": "event", "topic": topic, **data})

    def _writer(self):
        while self.alive:
            value = self.outgoing.get()
            if value is None:
                break
            print(json.dumps(value, ensure_ascii=True, default=str), flush=True)

    def _play_events(self):
        while self.alive:
            try:
                event = self.play_events.get(timeout=.25)
            except queue.Empty:
                continue
            self.emit("play", **event)

    def _hotkey_down(self, key):
        if key != keyboard.Key.f8 or key in self.last_keys:
            return
        self.last_keys.add(key)
        self._f8_long = False
        self._f8_engine = self.engine.thread if self.engine.thread and self.engine.thread.is_alive() else None
        if self._f8_engine:
            self._f8_timer = threading.Timer(2.0, self._f8_hold)
            self._f8_timer.daemon = True
            self._f8_timer.start()

    def _f8_hold(self):
        if keyboard.Key.f8 in self.last_keys and self.engine.thread is self._f8_engine:
            self._f8_long = True
            self.engine.stop()

    def _hotkey_up(self, key):
        if key != keyboard.Key.f8 or key not in self.last_keys:
            return
        self.last_keys.discard(key)
        timer = getattr(self, "_f8_timer", None)
        if timer:
            timer.cancel()
        if self._f8_long:
            return
        try:
            if self.recording and self.recording.poll() is None:
                self._stop_recording()
            elif self.engine.thread and self.engine.thread.is_alive():
                if self.engine.takeover_event.is_set():
                    self.engine.resume()
                else:
                    self.engine.takeover_event.set()
                    self.engine._release()
                    self.engine._emit(status="Manual human takeover", stage="takeover")
            else:
                self.emit("shortcut", action="toggle")
        except Exception as exc:
            self.emit("bridge", status=str(exc), stage="error")

    def _relay(self, process, topic):
        try:
            for line in process.stdout:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict) and "kind" in parsed:
                        self.emit(topic, kind=parsed["kind"], data=parsed, line=line)
                        continue
                except ValueError:
                    pass
                self.emit(topic, line=line)
            status = process.wait()
            if topic == "recording" and self.recording is process and self.record_stop_file is not None:
                self.record_stop_file.unlink(missing_ok=True)
                self.record_stop_file = None
            self.emit(topic, stage="exited", exit_code=status,
                      status="Finished" if status == 0 else "Process exited: " + str(status))
        except Exception as exc:
            self.emit(topic, stage="error", status=str(exc))

    def _relay_worker_file(self, process, path, topic):
        try:
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                while True:
                    line = stream.readline()
                    if line:
                        line = line.rstrip("\r\n")
                        try:
                            parsed = json.loads(line)
                            if isinstance(parsed, dict) and "kind" in parsed:
                                self.emit(topic, kind=parsed["kind"], data=parsed, line=line)
                                continue
                        except ValueError:
                            pass
                        self.emit(topic, line=line)
                    elif process.poll() is not None:
                        break
                    else:
                        time.sleep(.1)
            status = process.wait()
            if topic == "recording" and self.recording is process and self.record_stop_file is not None:
                self.record_stop_file.unlink(missing_ok=True)
                self.record_stop_file = None
            self.emit(topic, stage="exited", exit_code=status,
                      status="Finished" if status == 0 else "Process exited: " + str(status))
        except Exception as exc:
            self.emit(topic, stage="error", status=str(exc))

    def _launch(self, command, topic, record=False):
        self.emit(topic, line="Launching: " + subprocess.list2cmdline(command))
        log_path = Path(tempfile.gettempdir()) / ("gameainet-" + topic + "-" + uuid4().hex + ".log")
        self.emit(topic, line="Worker output file: " + str(log_path))
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with log_path.open("wb") as output:
            proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=subprocess.STDOUT, env=env,
                                    creationflags=CREATE_FLAGS, close_fds=True)
        if record:
            self.recording = proc
        self.emit(topic, stage="launching", status="Worker launched; waiting for output", pid=proc.pid)
        threading.Thread(target=self._relay_worker_file, args=(proc, log_path, topic), daemon=True).start()
        return proc

    def _start_recording(self, args):
        if self.recording is not None and self.recording.poll() is None:
            raise ValueError("Recording already active")
        if self.training and self.training.poll() is None:
            raise ValueError("Stop training before recording")
        if self.engine.thread and self.engine.thread.is_alive():
            raise ValueError("Stop AI control before recording")
        output = str(Path(args["output"]).expanduser().resolve())
        Path(output).mkdir(parents=True, exist_ok=True)
        fps = float(args.get("fps", 5))
        width, height = int(args.get("width", 960)), int(args.get("height", 540))
        if not (math.isfinite(fps) and 0 < fps <= 120 and width >= 16 and height >= 16):
            raise ValueError("Invalid recording FPS or resolution")
        argv = [sys.executable, "-u", str(RECORD_SCRIPT), "--output", output,
                "--fps", str(fps), "--size", str(width), str(height),
                "--format", str(args.get("format", "jpeg")),
                "--quality", str(int(args.get("quality", 85))),
                "--mode", str(args.get("mode", "screenshots")),
                "--yolo", str(args.get("weights", "yolo11n.pt")),
                "--confidence", str(float(args.get("confidence", .25)))]
        if args.get("area") == "center":
            argv.extend(["--center-fraction", str(float(args.get("center_fraction", 0.5))),
                         "--center-ratio", str(args.get("center_ratio", "16:9"))])
        if args.get("area") == "window":
            hwnd = int(args.get("hwnd", 0))
            if not any(w == hwnd for w, _ in windows_list()):
                raise ValueError("Choose a visible game window before recording")
            argv.extend(["--window", str(hwnd)])
        else:
            argv.extend(["--source", str(int(args.get("display", 1)))])
        if not args.get("keyboard", True):
            argv.append("--no-keyboard")
        if not args.get("mouse_movement", True):
            argv.append("--no-mouse-movement")
        if not args.get("mouse_buttons", True):
            argv.append("--no-mouse-buttons")
        if not args.get("scroll", True):
            argv.append("--no-scroll")
        if args.get("audio", False):
            argv.append("--audio")
        self.record_stop_file = Path(tempfile.gettempdir()) / ("gameainet-stop-" + uuid4().hex)
        argv.extend(["--stop-file", str(self.record_stop_file)])
        self.last_record = dict(args)
        self.recording = self._launch(argv, "recording", record=True)
        self.emit("recording", stage="starting", status="Waiting for first captured frame")
        return {"pid": self.recording.pid}

    def _stop_recording(self):
        if self.recording is None or self.recording.poll() is not None:
            return {"status": "idle"}
        # A stop-file is polled inside the capture loop. It allows frames.csv
        # and events.csv to be flushed even from a GUI process without a console.
        if self.record_stop_file is not None:
            self.record_stop_file.write_text("stop", encoding="utf-8")
        else:
            self.recording.terminate()
        process = self.recording
        self.emit("recording", stage="stopping", status="Saving recording")
        def stop_watchdog():
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.emit("recording", line="Recorder did not stop within 8 seconds; terminating stalled process")
                process.kill()
        threading.Thread(target=stop_watchdog, daemon=True).start()
        return {"status": "stopping"}

    def _start_training(self, args):
        if self.training is not None and self.training.poll() is None:
            raise ValueError("Training already active")
        if self.recording and self.recording.poll() is None:
            raise ValueError("Stop recording before training")
        if self.engine.thread and self.engine.thread.is_alive():
            raise ValueError("Stop AI control before training")
        mode = args.get("approach", "advanced")
        if mode not in TRAIN_SCRIPTS:
            raise ValueError("Invalid training approach")
        operation = args.get("operation", "train")
        if operation not in ("train", "prepare") or mode == "advanced" and operation != "train":
            raise ValueError("Unsupported operation for this training approach")
        dataset = Path(args["dataset"]).expanduser().resolve()
        output = Path(args["output"]).expanduser().resolve()
        if not dataset.is_dir():
            raise ValueError("Recording dataset does not exist: " + str(dataset))
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(TRAIN_SCRIPTS[mode])]
        if mode != "advanced":
            command.append(operation)
        command.extend(["--dataset", str(dataset), "--output", str(output)])
        options = args.get("options", {})
        for key, value in options.items():
            if key not in ALLOWED[mode]:
                raise ValueError("Unsupported training option: " + key)
            if value is not None and str(value) != "":
                command.extend(["--" + key, str(value)])
        for flag in args.get("flags", []):
            if flag not in FLAGS[mode]:
                raise ValueError("Unsupported training flag: " + flag)
            command.append("--" + flag)
        self.training = self._launch(command, "training")
        self.emit("training", stage="started", status=mode + " " + operation + " started")
        return {"pid": self.training.pid, "approach": mode}

    def _stop_training(self):
        if self.training and self.training.poll() is None:
            self.training.terminate()
            self.emit("training", stage="stopping", status="Stopping training")
        return {"status": "stopping"}

    def _start_play(self, args):
        hwnd = int(args.get("hwnd", 0))
        if not any(w == hwnd for w, _ in windows_list()):
            raise ValueError("Select an available game window")
        if self.recording and self.recording.poll() is None:
            raise ValueError("Stop recording before playing")
        if self.training and self.training.poll() is None:
            raise ValueError("Stop training before playing")
        self.last_play = dict(args)
        self.engine.start(hwnd, args["checkpoint"], float(args.get("threshold", .70)),
                          args.get("correction_root"), args.get("speed_session"),
                          unlimited=bool(args.get("unlimited", False)),
                          speed_limit=float(args.get("speed_limit", 0)),
                          recovery_wait=float(args.get("recovery_wait", 0)),
                          recovery_pulse=float(args.get("recovery_pulse", .5)), key_mapping=args.get("key_mapping"))
        self.emit("play", stage="starting", status="Starting AI controller")
        return {"status": "starting"}

    def _start_analysis(self, args):
        if self.analysis and self.analysis.poll() is None:
            raise ValueError("An analysis process is already running")
        if self.training and self.training.poll() is None:
            raise ValueError("Stop training before running an analysis")
        kind = args.get("kind")
        output = Path(args["output"]).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        if kind == "benchmark":
            dataset = Path(args["dataset"]).expanduser().resolve()
            if not dataset.is_dir():
                raise ValueError("Recording dataset directory is missing")
            command = [sys.executable, "-u", str(ROOT / "training" / "detector_benchmark.py"),
                       "--dataset", str(dataset), "--output", str(output),
                       "--count", str(int(args.get("count", 200))),
                       "--confidence", str(float(args.get("confidence", .25)))]
            bundled = ROOT / "models" / "yolo26s-sem-driving-v1.pt"
            if bundled.is_file():
                command.extend(["--fine-tuned-weights", str(bundled)])
        elif kind == "architecture":
            command = [sys.executable, "-u", str(ROOT / "training" / "architecture_graph.py"),
                       "--output", str(output), "--checkpoints", str(args.get("checkpoints",""))]
        else:
            raise ValueError("Unknown analysis type")
        self.analysis = self._launch(command, "analysis")
        self.emit("analysis", stage="started", status="Running " + kind)
        return {"pid": self.analysis.pid}

    def _stop_analysis(self):
        if self.analysis and self.analysis.poll() is None:
            self.analysis.terminate()
        return {"status": "stopping"}

    def _speed_sessions(self, args):
        dataset = Path(args["dataset"]).expanduser().resolve()
        if not dataset.is_dir():
            raise ValueError("Recording dataset does not exist")
        folders = [dataset] if (dataset / "frames.csv").is_file() else sorted(
            p.parent for p in dataset.rglob("frames.csv"))
        result = []
        for folder in folders:
            try:
                with (folder / "frames.csv").open(newline="", encoding="utf-8-sig") as file:
                    frames = [row for row in csv.DictReader(file)
                              if row.get("file") and (folder / row["file"]).is_file()]
                if not frames:
                    continue
                sample = frames[len(frames) // 2]
                saved = folder / "speed_region.json"
                region = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else None
                result.append({"folder": str(folder), "image": str(folder / sample["file"]),
                               "width": int(float(sample.get("width") or 960)),
                               "height": int(float(sample.get("height") or 540)),
                               "region": region})
            except (OSError, ValueError, KeyError) as exc:
                self.emit("utility", status="Skipping " + str(folder) + ": " + str(exc))
        return {"sessions": result}

    def _speed_pick_color(self, args):
        from PIL import Image
        with Image.open(args["image"]) as source:
            image = source.convert("RGB")
            x = max(0, min(image.width - 1, round(float(args["x"]) * image.width)))
            y = max(0, min(image.height - 1, round(float(args["y"]) * image.height)))
            r, g, b = image.getpixel((x, y))
        return {"color": "#{:02X}{:02X}{:02X}".format(r, g, b)}

    def _speed_test(self, args):
        import numpy as np
        from PIL import Image
        sys.path.insert(0, str(ROOT / "training"))
        from speed_ocr import read_speed, prepare_crop
        with Image.open(args["image"]) as source:
            frame = np.array(source.convert("RGB"))
        region = args["region"]
        speed = read_speed(frame, region)
        _, prepared = prepare_crop(frame, region)
        preview = ""
        if prepared is not None:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as file:
                preview = file.name
            Image.fromarray(prepared).save(preview)
            self.temporary_previews.append(Path(preview))
        return {"speed_kmh": speed, "input": preview}

    def _equalize_plan(self, args):
        dataset = Path(args["dataset"]).expanduser().resolve()
        if not dataset.is_dir() or (dataset / "frames.csv").exists():
            raise ValueError("Choose the parent recordings folder")
        sys.path.insert(0, str(ROOT / "training"))
        from equalize_dataset import plan
        jobs = plan(dataset)
        return {"original_sessions": len(jobs),
                "split_sessions": sum(job[3] for job in jobs),
                "dataset": str(dataset)}

    def _equalize_run(self, args):
        dataset = Path(args["dataset"]).expanduser().resolve()
        if self.utility and self.utility.poll() is None:
            raise ValueError("Another dataset utility is running")
        if (self.recording and self.recording.poll() is None) or (
            self.training and self.training.poll() is None):
            raise ValueError("Stop recording/training before dataset equalization")
        # No tkinter window: the native UI already requested confirmation.
        self.utility = self._launch(
            [sys.executable, "-u", str(ROOT / "training" / "equalize_dataset.py"),
             "--dataset", str(dataset), "--yes"], "utility")
        return {"pid": self.utility.pid}

    def dispatch(self, command, args):
        if command == "checkpoint_keys":
            import torch
            checkpoint = Path(args["checkpoint"])
            if checkpoint.suffix.lower() in (".keras", ".h5"):
                sidecar = checkpoint.with_suffix(".gameainet.json")
                state = json.loads(sidecar.read_text(encoding="utf-8"))
                if state.get("model_format") != "gameainet-keras-mlp-v1" or state.get("mode") != "mlp":
                    raise ValueError("Not a GameAINet Keras MLP metadata file.")
            else:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            mode = state.get("mode", "advanced")
            keys = state["features"]["keys"] if mode == "mlp" else state["keys"] if mode == "simple" else [int(k[1:]) for k in state["vocab"] if k.startswith("k")]
            return {"mode": mode, "keys": [int(k) for k in keys], "platform": state.get("platform", "")}
        if command == "dataset_keys":
            from collections import Counter
            root = Path(args["dataset"]).resolve()
            if not root.is_dir():
                raise ValueError("Dataset directory does not exist")
            counts = Counter()
            sessions = 0
            for file in root.rglob("events.csv"):
                with file.open(newline="", encoding="utf-8-sig") as stream:
                    sessions += 1
                    for row in csv.DictReader(stream):
                        if row.get("type") == "key_down" and row.get("keycode"):
                            try:
                                counts[int(row["keycode"])] += 1
                            except ValueError:
                                continue
            return {"sessions": sessions, "keys": [{"code": k, "count": v} for k, v in sorted(counts.items())]}
        if command == "compute_info":
            import torch
            cuda = torch.cuda.is_available()
            return {"device": "CUDA" if cuda else "CPU", "gpu": torch.cuda.get_device_name(0) if cuda else "", "torch": torch.__version__, "cuda": torch.version.cuda}
        if command == "ping":
            return {"version": 1, "platform": sys.platform}
        if command == "list_windows":
            return {"windows": [{"hwnd": w, "title": title} for w, title in windows_list()]}
        if command == "list_displays":
            with mss() as screen:
                return {"displays": [{"id": i, **s} for i, s in enumerate(screen.monitors[1:], 1)]}
        if command == "record_start":
            return self._start_recording(args)
        if command == "record_stop":
            return self._stop_recording()
        if command == "train_start":
            return self._start_training(args)
        if command == "train_stop":
            return self._stop_training()
        if command == "play_start":
            return self._start_play(args)
        if command == "play_stop":
            self.engine.stop()
            return {"status": "stopping"}
        if command == "play_resume":
            self.engine.resume()
            return {"status": "resumed"}
        if command == "speed_sessions":
            return self._speed_sessions(args)
        if command == "speed_pick_color":
            return self._speed_pick_color(args)
        if command == "speed_test":
            return self._speed_test(args)
        if command == "equalize_plan":
            return self._equalize_plan(args)
        if command == "equalize_run":
            return self._equalize_run(args)
        if command == "analysis_start":
            return self._start_analysis(args)
        if command == "analysis_stop":
            return self._stop_analysis()
        if command == "status":
            return {"recording": bool(self.recording and self.recording.poll() is None),
                    "training": bool(self.training and self.training.poll() is None),
                    "playing": bool(self.engine.thread and self.engine.thread.is_alive())}
        raise ValueError("Unknown command: " + str(command))

    def run(self):
        try:
            for line in sys.stdin:
                request_id = None
                try:
                    request = json.loads(line)
                    request_id = request.get("id")
                    data = self.dispatch(request["command"], request.get("args") or {})
                    self.outgoing.put({"type": "response", "id": request_id, "ok": True, "data": data})
                except Exception as exc:
                    self.outgoing.put({"type": "response", "id": locals().get("request_id"),
                                       "ok": False, "error": str(exc)})
        finally:
            self.shutdown()

    def shutdown(self):
        self.engine.stop()
        self._stop_recording()
        self._stop_training()
        self._stop_analysis()
        if self.utility and self.utility.poll() is None:
            self.utility.terminate()
        for path in self.temporary_previews:
            path.unlink(missing_ok=True)
        self.hotkeys.stop()
        self.alive = False
        self.outgoing.put(None)


if __name__ == "__main__":
    NativeBridge().run()
