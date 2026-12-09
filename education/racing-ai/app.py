"""Cross-platform prototype: record YOLO features and key events, or play with ONNX.

python app.py record --seconds 60 --output session.jsonl
python app.py play --model student.onnx
"""
from __future__ import annotations

import argparse
import threading
import time

import numpy as np
from mss import mss
from PIL import Image
from pynput import keyboard

from core import CLASSES, FEATURE_COUNT, KEYS, PLAN_LENGTH, encode, build_plan, save_jsonl

KEY_NAMES = {
    keyboard.Key.up: 'up', keyboard.Key.down: 'down',
    keyboard.Key.left: 'left', keyboard.Key.right: 'right'
}


class KeyEvents:
    def __init__(self):
        self.events = []
        self.held = set()
        self.lock = threading.Lock()
        self.listener = keyboard.Listener(on_press=self.press, on_release=self.release)

    def press(self, key):
        self.transition(key, True)

    def release(self, key):
        self.transition(key, False)

    def transition(self, key, down):
        name = KEY_NAMES.get(key)
        if not name:
            return
        with self.lock:
            if (name in self.held) == down:
                return
            if down:
                self.held.add(name)
            else:
                self.held.discard(name)
            self.events.append((time.monotonic(), name, down))

    def __enter__(self):
        self.listener.start()
        return self

    def __exit__(self, *_):
        self.listener.stop()


class Vision:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def features(self, frame):
        height, width = frame.shape[:2]
        result = self.model.predict(frame, verbose=False, conf=0.25)[0]
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls.item())
                if cls in CLASSES:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    boxes.append([cls, float(box.conf.item()), x1, y1, x2, y2])
        return encode(boxes, width, height), boxes


def screenshot(screen, monitor):
    shot = screen.grab(monitor)
    return np.asarray(Image.frombytes('RGB', (monitor['width'], monitor['height']), shot.rgb))


def monitor_at(screen, index):
    if index < 1 or index >= len(screen.monitors):
        raise ValueError(f'Monitor {index} unavailable; found {len(screen.monitors)-1}')
    return screen.monitors[index]


def record(args):
    vision = Vision(args.yolo)
    samples = []
    with mss() as screen, KeyEvents() as keys:
        monitor = monitor_at(screen, args.monitor)
        start = time.monotonic()
        next_frame = start
        print('Recording; focus game window. Ctrl+C to finish.')
        try:
            while time.monotonic() - start < args.seconds:
                now = time.monotonic()
                if now < next_frame:
                    time.sleep(min(0.01, next_frame - now))
                    continue
                frame = screenshot(screen, monitor)
                features, boxes = vision.features(frame)
                samples.append({
                    'timestamp': now, 'features': features.tolist(),
                    'detections': boxes, 'width': monitor['width'],
                    'height': monitor['height']
                })
                next_frame = max(next_frame + 1/args.fps, time.monotonic())
        except KeyboardInterrupt:
            pass
        if samples:
            time.sleep(args.horizon)  # collect future key transitions for last frame
        with keys.lock:
            events = list(keys.events)
    for sample in samples:
        sample['plan'] = build_plan(events, sample['timestamp'], args.horizon)
    save_jsonl(args.output, samples)
    print(f'Saved {len(samples)} labeled frames to {args.output}')


class StudentModel:
    """ONNX output [1,10,7]: offset, 5 key logits, key-down logit."""
    def __init__(self, path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) != 2 or shape[1] != FEATURE_COUNT:
            raise ValueError(f'Model input must be [batch,{FEATURE_COUNT}], got {shape}')

    def predict(self, features, horizon):
        output = self.session.run(
            None, {self.input: features.reshape(1, -1).astype(np.float32)}
        )[0]
        if output.shape != (1, PLAN_LENGTH, 7):
            raise ValueError(f'Model output must be [1,{PLAN_LENGTH},7], got {output.shape}')
        raw = output[0]
        offsets = np.clip(raw[:, 0], 0, horizon)
        plan = []
        for i in np.argsort(offsets, kind='stable'):
            key = (*KEYS, 'none')[int(np.argmax(raw[i, 1:6]))]
            plan.append([float(offsets[i]), key, bool(raw[i, 6] > 0), 0.0])
        for i in range(len(plan) - 1):
            plan[i][3] = max(0.0, plan[i+1][0] - plan[i][0])
        plan[-1][3] = max(0.0, horizon - plan[-1][0])
        return plan


def play(args):
    vision = Vision(args.yolo)
    model = StudentModel(args.model)
    controller = keyboard.Controller()
    keycodes = {name: getattr(keyboard.Key, name) for name in KEYS}
    held = set()
    print('Game control starts in 3 seconds. Ctrl+C stops; held keys released.')
    time.sleep(3)
    try:
        with mss() as screen:
            monitor = monitor_at(screen, args.monitor)
            while True:
                features, _ = vision.features(screenshot(screen, monitor))
                plan = model.predict(features, args.horizon)
                start = time.monotonic()
                for offset, key, down, delay in plan:
                    if key == 'none':
                        continue
                    while time.monotonic() - start < offset:
                        time.sleep(0.002)
                    if down and key not in held:
                        controller.press(keycodes[key])
                        held.add(key)
                    elif not down and key in held:
                        controller.release(keycodes[key])
                        held.remove(key)
                while time.monotonic() - start < args.horizon:
                    time.sleep(0.005)
    except KeyboardInterrupt:
        print('Stopped.')
    finally:
        for key in held:
            controller.release(keycodes[key])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('record', 'play'):
        p = sub.add_parser(name)
        p.add_argument('--yolo', default='yolo11n.pt')
        p.add_argument('--monitor', type=int, default=1)
        p.add_argument('--horizon', type=float, default=2.0)
        if name == 'record':
            p.add_argument('--seconds', type=float, default=30)
            p.add_argument('--fps', type=float, default=5)
            p.add_argument('--output', default='session.jsonl')
        else:
            p.add_argument('--model', required=True)
    args = parser.parse_args()
    if args.horizon <= 0 or args.horizon > 10:
        parser.error('horizon must be in (0,10]')
    if args.mode == 'record':
        record(args)
    else:
        play(args)


if __name__ == '__main__':
    main()
