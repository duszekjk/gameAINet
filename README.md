# GameAINet

**GameAINet** is an experimental macOS and Windows application for learning to play games from recorded human gameplay. It combines native **SwiftUI / ScreenCaptureKit** on macOS and **C# / WinUI 3** on Windows with shared **PyTorch** training and inference. Its workflow is **Record → Train → Play**.

This is a research prototype, not a general-purpose game-playing agent. Successful autonomous gameplay is not guaranteed; behavior depends heavily on recording quality, action distribution, model training and the game's input handling.

## Installation — macOS and Windows

Install once, then launch GameAINet from Applications (Mac) or the desktop / Start menu (Windows). The installers keep the Python environment and source checkout in a permanent per-user directory. Do not move or delete that directory.

### macOS (26 or later)

Install [Homebrew](https://brew.sh) if Graphviz is missing; the shared setup script installs and verifies Graphviz. One-time prerequisites: [Xcode](https://developer.apple.com/xcode/) with Swift 6.2 or newer (open it once to finish setup), Git, and [Python 3.11](https://www.python.org/downloads/). Open Terminal and paste the entire block:

```bash
mkdir -p "$HOME/Library/Application Support"
cd "$HOME/Library/Application Support"
git clone --branch master https://github.com/duszekjk/gameAINet.git
cd gameAINet
bash scripts/install-macos.sh
```

The installer builds and signs `~/Applications/GameAINet.app` locally and opens it. Find it in Finder → Home → Applications or Spotlight. Grant Screen Recording, Accessibility and Input Monitoring when requested; restart the app after granting permissions. Keep the checkout in place because the Swift backend paths reference it.

For development, run `bash training/setup.sh`, then `.venv/bin/python -m pip install -r training/mlp-requirements.txt` and `swift run GameAINet` from the checkout, or open Package.swift in Xcode. Apple Silicon uses MPS for supported PyTorch operations.

### Windows (10/11 x64; Windows 11 ARM via x64 emulation, experimental)

Use **PowerShell** for all Windows commands below. Laboratory students should install in Downloads.

**1. Install missing prerequisites (administrator PowerShell):**

```powershell
winget install --id Git.Git --exact --accept-package-agreements --accept-source-agreements
winget install --id Python.Python.3.11 --exact --architecture x64 --accept-package-agreements --accept-source-agreements
winget install --id Microsoft.DotNet.SDK.10 --exact --architecture x64 --accept-package-agreements --accept-source-agreements
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-package-agreements --accept-source-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.ManagedDesktopBuildTools --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Restart PowerShell after installation. Verify `git --version`, `py -3.11-64 --version` and `dotnet --list-sdks`.

**2. Download the source (normal PowerShell):**

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\Downloads\driving\gameai"
Set-Location "$env:USERPROFILE\Downloads\driving\gameai"
git clone --branch master https://github.com/duszekjk/gameAINet.git
```

Skip cloning if the repository already exists there.

**3. Install and launch:**

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-windows.ps1
```

The installer creates or reuses `.venv` inside the checkout and publishes the native application. It queries NVIDIA compute capability: CUDA 12.6 for older supported GPUs (including GTX 1070, CC 6.1), CUDA 12.8 for CC 7.5 or newer, CPU if no supported GPU is detected. For laboratory GTX 1070 computers, explicitly select CUDA 12.6 if necessary:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-windows.ps1 -Compute cu126
```

The installer replaces PyTorch when switching backends and tests an actual GPU operation. If CUDA fails, check the NVIDIA driver or use `-Compute cpu` (also recommended for Parallels with x64 Python and .NET). Do not use CUDA 12.8 on GTX 1070.

**4. Launch subsequently:**

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
.\windows\native\installed\GameAINet.Windows.exe
```

**5. Update or repair an existing Git checkout (close GameAINet first):**

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
git pull --ff-only
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-windows.ps1 -Compute cu126
```

Use the explicit `cu126` option on GTX 1070 computers; omit it for automatic selection on other hardware. Keep the checkout in place. If installation fails, report the output preceding `Command failed`. Clean-machine installation and the updated CUDA selection have not yet been verified on Windows.

### Updating

Close GameAINet, open the same checkout, run `git pull --ff-only`, and repeat the corresponding installer script. Do not clone again. Recordings and checkpoints are not removed by the installers. These instructions target the integrated master branch. Clean-machine installation has not been independently verified.

### Check the installation

Run the following with the repository's Python executable (`.venv/bin/python` on macOS, `.\.venv\Scripts\python.exe` on Windows):

```text
-m pip check
-c "import torch, torchvision, PIL, numpy, ultralytics, cv2, huggingface_hub, onnxruntime; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

Append each line separately to the Python executable. On Windows also check `import tkinter, pynput`.

### Laboratory G student workflow — Record → Preprocess → Colab → Play

The **student edition on `master`** hides the Advanced Vision, Simple Vision and YOLO + MLP **training controls** on Windows and macOS. Their implementation remains in the source tree. Game capture, object detection, road segmentation, speed OCR, preprocessing preview images, feature export and Play remain available.

1. Open **[Drive Your City](https://driveyourcity.com/)** in a suitable browser window.
2. In **Record**, select the game window and recordings directory. Set **5 FPS**, record multiple sessions totaling approximately **one hour** (nominally **18,000 frames**) and verify `frames.csv`, `events.csv` and screenshots.
3. Configure the speedometer OCR region in **Record** if a speedometer is displayed.
4. In **Training**, select **YOLO + MLP** as the approach; the student interface exposes **preprocessing only**. Select the detector and recording/output directories, click **Preprocess**, and inspect the YOLO, road and speed visualizations. The exported `mlp/preprocessed/*.npz` and corresponding `*.json` contain numerical MLP features and action labels; do not upload screenshots to Colab.
5. In the **Laboratory G Colab notebook**, combine your personal features with the provided numerical reference dataset, split approximately **90%/5%/5%** into training/validation/testing, design and train at least two MLP iterations using **PyTorch or TensorFlow**, and compare validation macro-F1.
6. In **Play**, select your exported `.pt` or `.keras` model, match the detector/keyboard mapping and demonstrate autonomous gameplay. A `.keras` model requires its matching `<name>.gameainet.json` sidecar in the same folder.

**Optional TensorFlow/Keras inference dependency (both platforms):** in the repository's existing Python virtual environment, run:

Windows PowerShell:
```powershell
.\.venv\Scripts\python.exe -m pip install -r training\keras-inference-requirements.txt
```

macOS Terminal:
```bash
.venv/bin/python -m pip install -r training/keras-inference-requirements.txt
```

The Python inference worker loads native Keras `.keras` (or legacy `.h5`) MLPs and their JSON metadata alongside existing PyTorch `.pt` files. Keras inference is optional: it is **not downloaded during the standard installation**. Use only a model and sidecar you trust. **The student notebook provides the exact export contract.** PyTorch `.pt` checkpoints must use the existing compatible MLP layer family.

Windows virtual-key codes and macOS CGKeyCodes differ; map each exported action to the correct game control. Synthetic input may be restricted by some games.

### Updating and troubleshooting

For normal Windows updates, use the rebuild-only procedure below. Reinstall dependencies only when required. On macOS, pull from the repository root and rebuild. If an import fails, check that pip and the application use the same local Python environment. If a pretrained download fails, check internet access and the model provider; use another detector if necessary. Optional MP4 import requires FFmpeg (macOS: `brew install ffmpeg`; Windows: install FFmpeg and add it to PATH). Network architecture requires native Graphviz `dot` as well as the Python package. On macOS rerun `bash training/setup.sh`; on Windows the installer attempts to install Graphviz, or run `winget install --id Graphviz.Graphviz -e` if needed.


#### Windows update without reinstalling dependencies (PowerShell)

Close GameAINet, then run:

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
git pull --ff-only
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\update-windows.ps1
```

The update script pulls the current branch, publishes the native Windows application and launches it. It preserves the existing Python environment, PyTorch/CUDA installation, recordings and projects. The first pull makes the new script available; on subsequent updates it can be omitted. .NET may restore required NuGet packages during compilation. If Python dependencies have changed, run the full installer separately.

#### Windows laboratory troubleshooting (PowerShell)

Run commands from your existing checkout, not from inside .venv:

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
git pull --ff-only
```

**GTX 1070 / CUDA error: no kernel image is available for execution on the device.** GTX 1070 has compute capability 6.1 and is incompatible with the CUDA 12.8 PyTorch wheels used by the original installer. Use the updated installer with CUDA 12.6:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-windows.ps1 -Compute cu126
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
```

If CUDA 12.6 still fails, report the GPU test output and driver version (`nvidia-smi`). CPU installation is a slower fallback (`-Compute cpu`). Do not reinstall CUDA 12.8 on GTX 1070.

**C# error CS0266 in PlayPage.cs (UIElement / FrameworkElement).** This was corrected on master in commit `b24513e`. Pull the latest source and rebuild without reinstalling Python:

```powershell
git pull --ff-only
dotnet publish .\windows\native\GameAINet.Windows.csproj -c Release -p:Platform=x64 -r win-x64 --self-contained true -o .\windows\native\installed
```

**Command failed: 1.** This is a generic installer error, not the underlying cause. Capture the full output:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-windows.ps1 -Compute cu126 2>&1 | Tee-Object -FilePath install.log
```

For compilation failures only, capture a separate build log:

```powershell
dotnet publish .\windows\native\GameAINet.Windows.csproj -c Release -p:Platform=x64 -r win-x64 --self-contained true -o .\windows\native\installed 2>&1 | Tee-Object -FilePath build.log
Select-String -Path .\build.log -Pattern 'error|błąd|warning|ostrzeżenie'
```

Report the first actual error, including its code, filename and line number. WMC1509 may accompany a failed C# compilation; investigate it separately if it persists after fixing the compiler error.

**PowerShell path or launch errors.** Do not use CMD syntax (`cd /d`, `%USERPROFILE%`, `start ""`). Use:

```powershell
Set-Location "$env:USERPROFILE\Downloads\driving\gameai\gameAINet"
Test-Path .\windows\native\installed\GameAINet.Windows.exe
.\windows\native\installed\GameAINet.Windows.exe
```

Only launch if the build succeeded and Test-Path returns True. If the repository is elsewhere, substitute its actual path. Do not delete recordings or the virtual environment merely because compilation failed.


## Speedometer OCR for YOLO + MLP

After recording, click **Configure speedometers for all sessions…** in the macOS Recording tab or **Configure speedometers…** in Windows Recording. The shared wizard shows the middle screenshot of each recording. Draw a tight rectangle around the speed **digits**, choose km/h or mph, and Continue. The rectangle carries forward into the next session and can be redrawn. Sessions without a visible speedometer can be skipped. The wizard stores normalized region coordinates in each session’s `speed_region.json` without modifying original screenshots. During YOLO preprocessing, aligned `speed.csv` files are written beside each session’s `frames.csv` (`file`, `t`, `speed_kmh`, `valid`).

Install the updated `training/mlp-requirements.txt` in the training Python environment. Speed OCR uses pretrained PaddleOCR recognition weights through RapidOCR and ONNX Runtime (CPU), without text detection or Tesseract. Select the text color using the color picker or sample a pixel from the screenshot, adjust tolerance, and inspect the original and filtered crops side by side. Filtering can be disabled. Color and tolerance carry forward with the rectangle and are saved per session. The recognition model is reused within each process. Changing the OCR engine or region invalidates the speed-enabled feature cache. A configured dataset adds two YOLO + MLP inputs: speed in km/h divided by 200 (clamped to 400 km/h), plus a validity flag. A missing OCR reading has validity 0, not a fictional stationary speed. Speed is extracted from every recorded frame during preprocessing and from the current screenshot during Play; this makes preprocessing slower. Existing checkpoints without speed retain their original input width. When playing, select the matching speedometer session in the Play tab. Reprocess/retrain when changing regions; old checkpoints do not magically gain the speed input. Speed-enabled and unconfigured sessions can coexist, but require careful dataset balancing.

## Shared projects

Recording, Training and Play use the **same selected project** across tabs. A project remembers recording configuration and dataset destination. The training output directory is associated with that project in local app preferences; it must be selected at least once, and should not be assumed to exist at a guessed path. A missing game window is not silently replaced by another window.

## 1. Record: collect demonstrations

Choose the game window (or display/crop), screenshot resolution, frame rate and JPEG/PNG encoding. Optional game audio capture records low-quality system audio, not microphone audio. Input monitoring records independently timestamped physical keyboard transitions, mouse-button transitions, mouse movement and optionally scrolling. Frame-rate settings do not limit the input-event timestamp frequency.

Each recording creates a session directory similar to:

```text
session_.../
  metadata.json
  frames.csv
  events.csv
  frames/
    ...
```

`frames.csv` describes captured screenshots and timing; `events.csv` describes input transitions and mouse movement. Metadata stores capture settings. The training dataset can be one session or a parent directory containing several sessions.

The dataset input-distribution visualization in the app helps identify dominant and rare controls. **Time spent holding W is not the same as the number of W-down transitions**: the model predicts transitions, so this distinction matters when interpreting class imbalance.

## 2. Reference training implementation (hidden in the student edition)

The following documents the preserved training backend for instructor and other-class development. **The student application does not expose a Start training action**; Laboratory G students must train their own MLPs externally in Colab.

### Advanced recurrent imitation learning

The Python trainer is `training/train.py`. It reads recorded frames and events and learns to predict up to **30 future keyboard/mouse-button events** and **30 future mouse movements**, including action timing. Its architecture includes:

- A selectable visual encoder: MobileNetV3 Small, ResNet18 or EfficientNet-B0.
- Multi-resolution visual context, input history, held-button/key state and a recurrent state with delayed memory taps.
- A **shared 512-feature control-history encoder** that jointly processes keyboard history (80), mouse history (80), previous keyboard predictions and previous mouse predictions.
- A **single autoregressive GRU** (1,024 hidden features) that predicts 30 steps of coordinated actions, with separate keyboard/button and mouse output projections. Both predictions feed back into the same GRU at the next step.
- Optional future-frame prediction, which also allows training with video-only demonstrations.

Training preserves chronological order **within each recording** and maintains independent recurrent state per session. The truncated-backpropagation (TBPTT) setting determines how many consecutive frames gradients traverse; it does not reset recurrent state after every window.

The first 90% of each session is used for training and the last 10% for validation. Validation inherits the preceding recurrent context, so it is **not a fully independent generalization benchmark**.

### Action-frequency weighting

The default `mse` mode uses **frequency-weighted MSE**, rather than plain MSE as its optimization objective:

1. Count keyboard down/up, mouse-button down/up and mouse-movement activity across **training frames only**.
2. Estimate each action's frequency from the number of frames in which it appears.
3. Give ordinary frames baseline weight **1×** and increase importance for frames with uncommon activity, using bounded inverse-square-root rarity.
4. Combine importance when several actions occur in a frame, capped at **10×**.
5. Normalize weights within a training batch before computing the loss.

This changes **how strongly a frame affects learning**, not its position in the recurrent sequence. Idle and common-action frames still contribute. The weighting is calculated from observed event transitions, not key-held duration.

In addition to per-frame frequency weighting, keyboard and mouse errors have **independent loss multipliers**, defaulting to **100× keyboard** and **500× mouse** (`--action-loss-scale` and `--mouse-loss-scale`). Both losses train the shared action decoder. These multipliers change the training objective, not the output encoding. The Training tab exposes separate controls for each multiplier.

The alternative `composite` (cross-entropy / BCE / Huber) objective remains available, but this frequency weighting currently applies to **MSE mode only**. The composite delay formulation differs from the current inference decoder; treat composite-trained checkpoints as experimental until decoding is aligned.

### Structured input dropout

Two optional, independent **training-only** input augmentations are enabled by default at **0.5% probability per training observation** (adjustable to Off, 0.1%, 0.5%, or 1% in the Training tab):

- **Current frame** (`--current-frame-dropout`): zeroes the current frame’s projected features after visual encoding. This leaves historical frames, the recurrent state and cached visual features intact.
- **Combined keyboard + mouse history** (`--control-history-dropout`): zeroes the two 80-value recorded control histories **together**, before the shared 512-feature control-history encoder. Previous keyboard/mouse predictions are intentionally preserved.

These augmentations are not applied in validation or Play. They do not remove historical frames or previous predictions. The model currently does not receive a separate dropout-availability indicator.

### Training plots and outputs

The Training tab displays:

- **Weighted training objective:** train/validation curves for the optimization loss.
- **Unweighted MSE:** a separate diagnostic plot calculated on the same outputs without frequency weights, for comparison.
- **Training and validation curves for both keyboard and mouse loss components**, training progress, ETA, inference latency, optional future-frame previews, and process logs.

**Checkpoint compatibility:** the shared action GRU and combined control-history encoder change parameter shapes. Checkpoints trained with the former separate decoder/history branches cannot be resumed; start a fresh training run. `config.json` records the loss multipliers, structured dropout probabilities and architecture identifiers.

The trainer writes `best.pt`, `latest.pt`, `config.json`, and `metrics.csv` to the chosen output directory. New training runs record unweighted-MSE columns; older runs cannot reconstruct them from previous metrics. More epochs can improve learning, but low loss alone does not establish reliable gameplay. Inspect prediction diversity and false positives as well.

### Persistent resized-frame cache

The trainer now creates a **lossless, versioned 224×224 PNG cache** under each session's `.gameainet-cache/224-bilinear-v1/` directory on first access. Original recorded images and event/metadata CSVs remain untouched. Only the highest resolution is stored; the 112×112 and 56×56 context levels are regenerated from it using the same bilinear resize sequence as before. Source-image modification times invalidate old cached frames. The cache is enabled by default; `--no-disk-image-cache` disables it.

Disk cache entries are generated lazily, so the first epoch may be slower. Existing in-memory caches remain enabled (default 16 GiB training and 4 GiB validation), meaning a second epoch may be served mainly from **RAM**, not disk. The cache does not by itself reduce the RAM size of cached three-level pyramids. PNG is lossless but may use more disk space than compressed source JPEGs; measure actual storage and throughput.

Each epoch logs disk cache hits, misses, errors, cumulative cache lookup/decode time and original decode/resize/write time, plus separate training/validation wall time and frames per second. Compare the second epoch's throughput with the first, and compare `--no-disk-image-cache` on the same dataset for an A/B test. The existing synchronized per-stage profiler still samples the first `--profile-steps` batches of each phase (default 8). Do not interpret its synchronization-heavy timing as steady-state throughput.

### Performance profiling and optimization priorities

The trainer includes a **synchronized diagnostic profiler**. By default, `--profile-steps 8` samples the first eight batched steps of each training/validation phase and emits a `train profiler (...): ... ms` or `val profiler (...): ... ms` message in the process logs. Use `--profile-steps 0` to disable this instrumentation. GPU/MPS synchronization makes these diagnostic timings more interpretable but introduces overhead: **do not treat them as normal end-to-end throughput**.

| Profile field | What the measured time includes | What to investigate if it dominates |
| --- | --- | --- |
| `prefetch_wait` | Waiting for prefetched CPU data to become available | Frame decoding, disk access, cache hit rate, prefetch depth and worker count |
| `cpu_stack` | Stacking prepared samples into a batch | Python-side tensor assembly, allocations and batch layout |
| `device_transfer` | Transferring the prepared tensors to the compute device | Transfer volume, tensor dtypes, pinned/efficient transfers where supported |
| `augmentation` | Image augmentation applied after transfer | Repeated image transformations and augmentation implementation |
| `recurrent_assembly` | Building recurrent state and delayed-memory tensors | Per-step concatenation, memory handling and Python overhead |
| `forward_and_loss` | Model forward pass and training/diagnostic loss calculations | Repeated visual encoding, autoregressive 30-step GRU loop, loss computations and redundant work |
| `backward` | Gradient backpropagation | Model size, recurrent unrolling, TBPTT length and autograd graph cost |
| `optimizer` | Optimizer update work | Update frequency, parameter count and optimizer overhead |

**Measured results:** No machine-specific profiler log or benchmark numbers are committed to this repository. Therefore the exact milliseconds, percentages and ranking of bottlenecks are **not established here**. Populate a measured table from actual training logs rather than assuming a stage is slow:

| Environment / configuration | Prefetch wait | CPU stack | Transfer | Augmentation | Recurrent assembly | Forward + loss | Backward | Optimizer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline — **not yet recorded** | — | — | — | — | — | — | — | — |

**Optimization work already implemented:** bounded parallel CPU prefetching (default four workers and eight steps ahead), image-feature caching, and batching image-encoder work across independent recurrent streams. These are implemented optimizations, **not measured speedup claims**.

**Next steps, in priority order of investigation (not a measured bottleneck ranking):**

1. **Collect representative profiler output and epoch throughput** on the target Mac, with the same dataset, model, batch size, TBPTT settings and cache configuration. Repeat after warm-up; compare both per-stage timings and full-epoch wall time.
2. **If `prefetch_wait` is high:** measure cache hit rate, decoding and disk throughput; vary `--prefetch-workers` and `--prefetch-steps`. Extra workers can increase memory pressure without improving throughput.
3. **If `forward_and_loss` or `backward` dominates:** profile the CNN separately from the joint 30-step action GRU, then test model/decoder changes without compromising action quality. Inspect the cost of full-horizon autoregressive decoding and recurrent gradients.
4. **If transfers, stacking or recurrent assembly dominate:** reduce avoidable copies and temporary tensors, and benchmark changes to batch/state assembly.
5. **Validate changes with real gameplay**, not only lower training loss or faster epochs. Mouse movements, keyboard timing, and their coordination are primary quality metrics.

The phase profiler covers selected initial steps and optimizer updates, so stage totals are **not necessarily normalized to identical operation counts**. Do not rank stages solely by the displayed cumulative milliseconds without accounting for sampling and execution frequency. The separate per-epoch inference-latency benchmark reports median and p95 prediction latency in `inference_latency.csv` when available; inference and training bottlenecks should be assessed separately.

### Gameplay videos without recorded inputs

Install `ffmpeg` and place MP4 files directly in the dataset directory for automatic frame extraction, or import manually:

```bash
python training/import_video.py /path/to/gameplay.mp4 /path/to/dataset/video_session_01 --fps 5
```

Enable **Predict four future RGB frames** for video-only sessions: they have no keyboard/mouse labels and therefore cannot directly supervise input prediction. The trainer can mix labeled recordings and video-only streams while keeping session memory separate.

See [training/README.md](training/README.md) for additional setup and training details.

## 3. Play: autonomous inference

In the **Play** tab, choose the shared project, select `best.pt` or `latest.pt` (or browse for a checkpoint), select the **specific game window**, and start control. The app captures the selected window at approximately **5 FPS**, sends frames and input history to a persistent Python worker (`training/play.py`), and maintains recurrent inference state.

Predicted keyboard/button transitions and mouse movements are scheduled with delays. **Each new prediction replaces pending actions**; already executed actions remain in effect. Repeated key-down commands for keys already held are ignored. Game focus is checked before sending an action; actions are blocked when another application is in front. Stop releases all AI-held keys and mouse buttons.

**Shortcuts:** use the controls shown in the active frontend. On some keyboards the Fn/Globe modifier is necessary, and macOS may reserve function keys.

### Stuck-prediction recovery

Play compares consecutive predictions, ignoring delay differences and small mouse-delta fluctuations. If effectively identical predictions persist for **2 seconds**, it may inject one **tiny random mouse movement** (about 0.3% of the window dimension). Further recovery movements are rate-limited to at most one every two seconds. Recovery runs only while predictions are fresh, the worker is running and the game is focused.

This is a simple exploration heuristic, **not** a detector of whether the game world is actually stuck. Legitimately constant predictions can also trigger it. It does not randomly press game keys.

### Live diagnostics

The Play tab shows captured frames, prediction count and age, model state, game focus, planned actions, executed and focus-blocked actions, cancelled pending actions, redundant key/button commands, currently held inputs, mouse-prediction diagnostics, executed mouse movements, and stuck/recovery status.

## Safety and limitations

- Test on a disposable/offline game state before allowing automated control. The agent can press unintended controls.
- System-wide synthetic input is not guaranteed to be recognized by every game; games using raw mouse input may behave differently.
- The controller checks **frontmost application identity**, not a guarantee that every input reaches only the intended window.
- Recovery is based on repeated **predictions**, not screen-motion analysis.
- Class weighting reduces frequency bias but does not ensure calibration, diverse predictions or good decisions. The default objective remains MSE-based.
- Training and inference require platform-specific testing for the particular game, hardware and permissions. This README describes the current implementation; it does not claim successful end-to-end gameplay validation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `Sources/GameAINet/` | SwiftUI application, recorder, project state, training and Play controllers |
| `windows/native/` | Native Windows WinUI 3 frontend |
| `windows/native_bridge.py` | Windows Python worker bridge |
| `scripts/install-macos.sh`, `scripts/install-windows.ps1` | Per-user installers |
| `windows/app.py` | Legacy Tkinter frontend; see [Windows notes](windows/README.md) |
| `training/train.py` | Dataset construction, model, loss functions, recurrent training and metrics |
| `training/play.py` | Persistent PyTorch inference worker and action decoding |
| `training/import_video.py` | Gameplay MP4 import |
| `training/setup.sh` | Local Python environment setup |
| `training/README.md` | Additional training documentation |
