# Windows recorder (GameAINet v2 dataset format)

The Windows recording entry point is `windows_record.py`. It records screenshots and/or YOLO detections (configurable),\nheld keys, key transitions, mouse movement, clicks, and scrolling into the same
session directory layout as the current macOS recorder. Screenshots-only mode **does not require\nYOLO, PyTorch or ONNX**. YOLO modes require Ultralytics. The earlier `app.py` YOLO → JSONL prototype remains
available for educational use but is not compatible with the main trainer.

## Installation (Windows 10/11, Python 3.10+)

```powershell
cd education\racing-ai
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r recording-requirements.txt
.\.venv\Scripts\python.exe windows_record.py --list-sources
.\.venv\Scripts\python.exe windows_record.py --source 1 --fps 10 --size 640 360 --output recordings
```

Choose the recording output with `--mode screenshots` (default), `--mode yolo`,\nor `--mode both`. For YOLO modes, install `pip install ultralytics`, and\noptionally set `--yolo model.pt` and `--confidence 0.25`. `both` runs detection\non the very same captured frame, using the same index and timestamp.\n`yolo` saves feature detections without image files; the shared image-based\ntrainer requires screenshots or both.\n\nBy default recording continues until Ctrl+C. To record for 60 seconds, add
`--seconds 60`. Add `--format png` for lossless screenshots.
Mouse and keyboard listeners capture **global** input: focus the game after
starting. Use `--no-keyboard` or `--no-mouse` to disable a stream.
Check Windows privacy/security software if capture or input hooks are blocked.

Each `recordings/session_*/` contains:
- `frames/000000.jpeg`, etc. — screenshots if enabled;\n- `detections.jsonl` — raw YOLO class, confidence and boxes if enabled;
- `frames.csv` — relative monotonic seconds, image filenames, dimensions and held keys/buttons;
- `events.csv` — timestamped key/button transitions, mouse movement and scroll;
- `metadata.json` — format version 2, capture settings and Windows VK keycode namespace.

The training loader in `training/train.py` accepts this directory format.
Pass `education/racing-ai/recordings` as the dataset path (or copy sessions
into the chosen dataset folder). Keep validation sessions in `val/` or
`validation/` if using the explicit validation split.

**Compatibility caveat:** Windows virtual-key codes differ from macOS CGKeyCodes.
The shared trainer can learn from Windows-only datasets; mixing OS recordings
needs a keycode conversion layer. The software does not inject inputs while
recording, and mouse raw deltas currently use cursor position differences,
not Windows Raw Input. Locked-cursor/relative-mouse games need a future Raw Input
backend. Capture is display-wide rather than window-only, so keep the game
visible and unobstructed. Hardware verification on a Windows machine is still required.

Run offline tests with `python -m unittest -v test_windows_record.py`.
