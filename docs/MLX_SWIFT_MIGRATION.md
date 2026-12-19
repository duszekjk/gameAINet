# Native MLX Swift training migration

## Status
Planning and compatibility scaffolding only. **No MLX trainer is currently implemented or enabled.** Python/PyTorch remains the working backend until each replacement passes parity tests.

## Verified baseline (master, 2026-12-19)
- Advanced vision: `training/train.py`, launched from `TrainingController.start()`; recurrent multi-input visual/action model, optional future-frame prediction, TBPTT and cached images.
- Simple vision: `training/simple_vision.py`, launched from `MLPTrainingController.start(... simple: true)`; single-image keyboard classifier, configurable torchvision encoder, balancing and exclusive-key semantics.
- MLP: `training/mlp_pipeline.py`, launched from `MLPTrainingController.start(... simple: false)`; YOLO/segmentation feature extraction followed by classifier training.
- Current checkpoints: `advanced/latest.pt`, `advanced/best.pt`, `simple/*.pt`, `mlp/*.pt`. These PyTorch files are not directly loadable by MLX.
- The current Swift package and Xcode target are **macOS-only**. iOS/iPadOS requires its own compatible app target and capture/input functionality.

## Target
Use native `mlx-swift` (`MLX`, `MLXNN`, `MLXOptimizers`) for Apple silicon; no Python runtime in the **training** path. Preserve the Python backend for Windows and optional macOS compatibility. Share the dataset schema and metrics/event contract, not model checkpoint encodings.

## Implementation stages
1. Define a `TrainingBackend` selection (`mlxSwift` / `pythonTorch`) with **capability detection**; persist separately per model. Keep Python selected until MLX for that mode can train, save and play a checkpoint. Do not select an unimplemented backend by default.
2. Introduce a Swift package training module that can be used from macOS and iOS/iPadOS targets; add `mlx-swift` dependency, explicit platform targets, background cancellation and GPU memory handling. Keep macOS-specific `AppKit` and `Process` APIs out of that module.
3. Build a platform-neutral dataset reader for `frames.csv`, `events.csv`, images and preprocessed YOLO features. Preserve chronological splits, key vocabulary, filter semantics, balancing, augmentation, cache allocation and deterministic validation.
4. Port MLP **training first** from cached numerical features, including heads, loss weighting, accuracy, metrics, and checkpoints. Existing YOLO preprocessing may remain Python initially on macOS, but iPad/iPhone need native or preprocessed inputs.
5. Port Simple Vision architectures, including pretrained encoder weights/normalization, freeze/unfreeze, multi-label and exclusive prediction, threshold tuning, augmentation, validation, checkpointing and MLX inference in Play.
6. Port Advanced recurrent vision, keyboard/mouse history, previous predictions, recurrent memory, TBPTT, future-frame and diversity losses, replay/validation, and the encoder families. Do not claim parity until outputs and gradients have been verified.
7. Save `manifest.json` with `backend`, `model_mode`, schema version, model architecture, preprocessing parameters, key mapping and checkpoint reference. Store MLX weights in separate files (e.g. `best.safetensors` / `latest.safetensors`); retain original `.pt` outputs unmodified.
8. Add native MLX inference for each MLX-trained model or a verified export path before declaring it playable. Update Play model selection and checkpoint discovery accordingly.
9. Wire native training into the existing progress/plots, EpochSignal uploads, previews, start/stop/resume, error reports, best-model selection and training summary. No UI regression is acceptable.
10. Validate numerically (same input/seed where feasible), train one epoch, resume checkpoint, infer/replay recorded sessions, measure memory and throughput on real Apple silicon and device. Enable Swift MLX as the default **per supported mode and device only after passing these gates**. Windows defaults to Python.

## Compatibility and risks
- A Python `.pt` checkpoint cannot be loaded as an MLX checkpoint simply by renaming it. Explicit conversion and numerical checks are needed.
- Apple MLX Swift officially demonstrates training on macOS and iOS, but device memory/thermal constraints and availability of specific encoders require evaluation.
- YOLO pretrained detectors in this repository are not automatically MLX-compatible. Treat detection/preprocessing as a separate port, and never describe YOLO feature extraction as native until converted.
- The repository's current `TrainingView.body` displays `StudentPreprocessingView`, hiding much of its full training UI. Restore the intended training UI separately rather than conflating migration with UX changes.

## Acceptance criteria
- All three model modes can be trained, resumed, evaluated and played in native Swift on supported Apple devices, with functional equivalence to the established Python options.
- Python remains usable and unchanged by default on Windows, selectable on macOS.
- Default switch to MLX is conditional on actual coverage. No fallback to a different architecture without visible disclosure.
- Unit tests cover dataset targets, splits, loss and checkpoint metadata; integration tests verify metrics events, Play, and error handling.
