# Windows training (shared macOS model)

Run from the repository root on Windows 10/11 with Python 3.10+:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
.\.venv\Scripts\python.exe windows\training_ui.py
```

Install [FFmpeg](https://ffmpeg.org/download.html) and add it to PATH to import MP4s.
The desktop interface launches the **same** `training/train.py` used by the macOS
SwiftUI Training tab. It exposes the same training flags, including model backbone,
losses, mouse mode, history/dropout, augmentation, pretrained initialization,
cache, prefetch, profiling, TBPTT, video-only streams, resume, and EpochSignal.
Settings persist in the user's home directory.

The training dataset should contain session directories with `frames.csv` and
the corresponding screenshots. Optional `events.csv` supplies controls. Put
validation sessions under `val/` or `validation/` for an explicit split;
otherwise the trainer retains its chronological split. YOLO-only recordings
do not have the images required by this image-based trainer. Use screenshots
or both when training the current model.

The Python trainer selects CUDA if available, then MPS on macOS, otherwise CPU.
Windows NVIDIA GPUs need a compatible CUDA PyTorch installation; follow the
official PyTorch installation selector. Non-NVIDIA Windows machines run on CPU
unless another backend is implemented. Checkpoint files are portable subject
to matching architecture, vocabulary, and supported PyTorch versions.

The UI streams console/JSON progress, shows epoch and profiler messages, and
supports starting/stopping training. The shared trainer writes `metrics.csv`,
`latest.pt`, `best.pt`, previews and other artifacts into the output folder.
Windows GPU and end-to-end UI behavior still require verification on real hardware.
