# GameAINet: educational racing AI prototype

This is a **separate educational module** in the existing GameAINet repository, primarily intended for Windows laboratory computers, also designed for macOS. The original SwiftUI application under `Sources/GameAINet/` and the advanced model pipeline under `training/` are unchanged.

**Status:** command-line prototype; core feature/plan tests pass, but Windows/macOS screen capture, input injection, YOLO detection and gameplay have **not** been validated end to end on hardware. It is not a packaged Windows app.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Recording

```bash
python app.py record --seconds 60 --fps 5 --output session.jsonl
```

The prototype captures **monitor 1** rather than a game window, records arrow-key transitions, runs `yolo11n.pt` over sampled frames and outputs JSONL data. Ultralytics may download YOLO weights on first use. Grant the appropriate screen recording/input permissions; actual recording FPS depends on inference speed.

Each row contains a monotonic timestamp, detection boxes, normalized fixed-length features, and a **ten-event future action plan**, padded with no-op actions. The default horizon is 2 seconds. Each action is:

```json
[offset_seconds, "left", true, delay_to_next_action_seconds]
```

Key names: `up`, `down`, `left`, `right`, `none`. Boolean `true` means key down and `false` means key up. Offsets refer to the current frame; delay is derived from consecutive offsets.

The feature vector is **110 float32 values**: ten object slots, each with a five-class one-hot vector (COCO car/motorcycle/bus/truck/traffic-light), normalized bounding-box center x/y, width/height, confidence and presence. Detections are ordered by confidence, then class and coordinates. This is a fixed *baseline*, not a reliable general-purpose racetrack perception system.

## Student training / Google Colab

```bash
pip install torch onnx
python train_example.py session.jsonl student.onnx --epochs 20
```

Input shape: `[batch, 110]`. Output shape: `[batch, 10, 7]`, where each action predicts time offset, 5 class logits, and key-down logit. The example uses a small MLP and **does not** provide a validation split, so it is only a starting point for the laboratory.

## Playing

```bash
python app.py play --model student.onnx
```

Focus the game within 3 seconds; use Ctrl+C to stop. The driver runs YOLO + the ONNX model, schedules ten key events, then captures a new frame. All pressed keys are released in the normal stop handler. Some games reject synthetic keyboard events; use an offline game without anti-cheat.

## Compatibility and later integration

This module shares a **conceptual workflow** with the existing macOS recorder and inference code, but it does not yet read their recording sessions or PyTorch `.pt` checkpoints. Future integration should specify a versioned cross-platform contract for timestamps and keycodes, YOLO features, and ONNX model metadata. Keep Mac SwiftUI and the teaching prototype independent until those formats are validated.

Known limitations: no GUI, capture is monitor-wide, only arrow keys are supported, YOLO may not recognize road/track geometry, live model control is open-loop within each two-second plan, no emergency global hotkey, and no verified Windows/macOS hardware test yet.

Test feature/plan encoding without installing YOLO:

```bash
python -m unittest -v test_core.py
```

No GitHub Actions workflow is added, to avoid unnecessary CI expenditure.
