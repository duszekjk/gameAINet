# Windows Play and Training

Run from the repository root with Python 3.10+ on Windows 10/11:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
.\.venv\Scripts\python.exe -m pip install Pillow pynput
.\.venv\Scripts\python.exe windows\app.py
```

The **Training** and **Play** tabs use the exact same PyTorch model,
checkpoint format, and Python inference/training scripts as macOS.
The Play tab selects a visible game window, loads `best.pt` or `latest.pt`,
captures its bounding rectangle at approximately 5 FPS, and sends the
same frame/history JSON protocol to `training/play.py`. Input injection
uses Win32 virtual key codes and mouse events. F12 is an emergency stop;
Stop releases all AI-held keys and mouse buttons.

**Important:** Windows virtual key codes and macOS CGKeyCodes are different.
Checkpoints with learned macOS key identities are **not automatically
compatible with Windows game controls**. Train on Windows recordings or
explicitly remap the checkpoint vocabulary and histories before playing.

When physical input is detected, AI control stops and the optional
correction destination receives a session with recent screenshot context,
new frames and human input events. It does not automatically restart AI.
The physical-input monitor uses a short suppression window for synthesized
events, not a fully reliable low-level injected-event discriminator;
validate takeover safety before using with a game.

Window capture uses Pillow ImageGrab and may include window borders,
overlays, or occlusion by other windows; exclusive fullscreen or
hardware-accelerated games may need a DXGI/Windows Graphics Capture
implementation. Mouse motion uses absolute cursor coordinates and
does not work reliably for games using locked relative/raw mouse input.
Windows GPU support requires an appropriate CUDA-enabled PyTorch build.
No Windows hardware validation has been performed.
