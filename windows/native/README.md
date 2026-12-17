# GameAINet for Windows — native WinUI 3

The Windows desktop is **C# / WinUI 3**, with **Python / PyTorch** as the gameplay recording, dataset, training, detector, OCR and inference backend. The old Tkinter app in `windows/app.py` remains temporarily as a fallback; the native interface does not use it.

The repository shares the same Python training entry points as macOS:
- Advanced vision: `training/train.py`
- Simple vision classifier: `training/simple_vision.py`
- Frozen YOLO detector + dense MLP: `training/mlp_pipeline.py`
- Live inference: `training/play.py`

The native front end and backend communicate through a newline-delimited JSON request/event protocol in `windows/native_bridge.py`.

## Installation

Use the [main README installation instructions](../../README.md#installation--macos-and-windows) to install the application and create desktop and Start menu shortcuts. On Windows 11 ARM (Parallels), use x64 Python and x64 emulation; runtime compatibility remains unverified.

## Developer build and run

On Windows 10/11, install Visual Studio with WinUI development support, the .NET 10 SDK, and Python 3.10+.

    py -3 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
    .\.venv\Scripts\python.exe -m pip install -r training\mlp-requirements.txt
    .\.venv\Scripts\python.exe -m pip install -r education\racing-ai\recording-requirements.txt
    .\.venv\Scripts\python.exe -m pip install mss pynput Pillow
    dotnet build windows\native\GameAINet.Windows.csproj -p:Platform=x64
    dotnet run --project windows\native\GameAINet.Windows.csproj -p:Platform=x64

Alternatively, set `GAMEAINET_PYTHON` to the complete Python executable path. The app searches parent folders for the repository root; launch from its source checkout, not from an isolated copied executable.

The Windows App SDK is deployed self-contained with the application; Python packages and detector weights remain external prerequisites.

## Projects and compatibility

Native projects use the same structure as macOS: `project.json`, `recordings/session_*/`, and `checkpoints/{advanced,simple,mlp}/` with each model’s `best.pt` and `latest.pt`.

**Important:** Windows virtual-key codes and macOS CGKeyCodes differ. A checkpoint trained on one OS is not automatically safe to control another OS’s games. Retrain on Windows recordings or explicitly remap keycodes and checkpoint vocabularies.

## Controls

- **F8:** Start or stop recording (once recording parameters were configured).
- **F9:** Start AI control, or resume after human takeover.
- **F12:** Emergency stop; release AI-held keys and mouse buttons.
- Recording stops through a polled stop-file and flushes session files normally.
- Play mode only injects input while the selected window is in the foreground. Physical input triggers human-correction recording.

The interface includes live recording feedback, three training approaches, loss histories, inference latency and throughput metrics, held input and action views, benchmark and experiment pages, a native speedometer OCR selector, and dataset equalization with native confirmation.

## Limits and validation

The Windows capture and injection layer is still the existing Win32/Pillow implementation; it is not equivalent to ScreenCaptureKit and can capture occluded window contents or fail on exclusive fullscreen games. Mouse injection may not work in games using relative/raw input.

- Windows game audio capture and parallel recording streams are not yet implemented; their native settings are intentionally not enabled.
- Architecture generation needs Graphviz and torchview on PATH.
- OCR needs packages referenced by `training/speed_ocr.py`.
- Successful CI compilation does not prove real Windows game capture, training, or play.
- This branch has not been Windows-hardware-validated. Test first with a safe foreground window, confirm F12 stops control and that keys are released.

Retain the Tkinter implementation until WinUI is validated on Windows. Do not merge solely on the basis of CI.
