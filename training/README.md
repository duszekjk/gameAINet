# Training environment (macOS)

From the repository root, run once:

```bash
git pull
bash training/setup.sh
swift run GameAINet
```

The setup installs native Graphviz through Homebrew if `dot` is missing (Homebrew must be installed first), verifies `dot -V`, and checks the Python torchview and graphviz imports. The setup creates a project-local `.venv`, installs PyTorch, torchvision, Pillow and NumPy, and prints whether Apple's MPS GPU backend is available. The Training tab defaults to `.venv/bin/python`; custom interpreters can still be selected.

Select either a session folder containing `frames.csv` and `events.csv`, or its parent folder containing one or two sessions. Choose an output folder for checkpoints and start training.

The prototype uses the first 90% of each session for training and final 10% for validation, carrying forward the recurrent state. It is intentionally not an independent validation benchmark. The TBPTT setting limits **gradient history**, not the lifetime of the recurrent state, which continues through the full recording. Batch size limits concurrently active session streams; sessions currently execute sequentially inside each training chunk.

Outputs: `latest.pt`, `best.pt`, `metrics.csv`, `config.json`. Training has not yet been verified end-to-end on macOS hardware.


## Mixed supervised and video-only training

Video-only session directories need `frames.csv` and their referenced image files;
`events.csv` may be absent. Import a gameplay video using ffmpeg:

```bash
brew install ffmpeg
python training/import_video.py /path/to/gameplay.mp4 /path/to/dataset/video_session_01 --fps 5
```

Put this directory alongside ordinary GameAINet session directories under the
training dataset root. Enable **Predict four future RGB frames** for video-only
training; without it there is no supervised target for unlabeled video.

`--video-streams 2` reserves up to two slots in each parallel-session group
for video-only recordings, filling unused slots with available full recordings.
`--tbptt-frames 4` backpropagates through four consecutive recurrent steps
before detaching memory. Set `--tbptt-frames 1` for the previous detached mode.
The current recurrent memory and the 10/20/40-frame delayed memory taps are
shared across all session types; gradients through these taps are truncated at
the selected window boundary.

Video-only samples receive a missing-controls availability flag and have no
keyboard/mouse supervision. Control loss uses only labeled streams; future-video
loss uses all streams with valid future targets. Imported videos do not yet
provide audio features: the current implementation adds mixed visual/control
training, not an audio encoder or audio prediction head.

The trainer maintains independent memory per session, including through the
chronological training/validation split. TBPTT consumes more GPU memory and
can reduce throughput; benchmark different window lengths.

### Drop-in MP4 imports

Put `.mp4` files directly in the dataset directory alongside existing session
folders. Starting training automatically extracts centrally cropped frames into
`<video_stem>_video/` once, then reuses the extraction on subsequent runs.
Changed source files or crop settings trigger a fresh extraction. Requires
`ffmpeg` on PATH (install using `brew install ffmpeg`).

The crop aspect ratio is taken from the first existing full recording's frame
dimensions, if available. Otherwise the fallback is 4:3 (overridable using
`--video-aspect-width` and `--video-aspect-height`). For a 16:9 video with
centered 4:3 gameplay, this removes left and right pillarboxing. Frame
extraction defaults to 5 FPS (override using `--video-fps`).

Only the extracted JPEGs are read during training; the MP4 is never decoded
in the training loop. Enable future-frame prediction for video-only sessions.

## Play: autonomous game control (macOS)

The **Play** tab uses `training/play.py` as a persistent Python inference
worker. Select the same project/output directory used for training, select
`best.pt` or `latest.pt`, refresh and explicitly select the game window,
then press **Start AI control**. Bring the game to the foreground within five
seconds. macOS must grant Screen Recording and Accessibility/Input Monitoring
permissions for capture and synthetic keyboard/mouse events.

The worker preserves the recurrent state across captures and decodes the
30-step keyboard/button and mouse prediction heads. Every new prediction
replaces all pending scheduled actions; already executed actions are retained.
The Play controller releases AI-held inputs on Stop or window close.
**Emergency stop:** Control + Option + Command + Escape.

The initial runtime uses the existing 5 FPS screen-capture cadence and runs
inference asynchronously without training. It has not been validated on
native macOS/MPS; verify capture, cursor coordinates, permission handling,
and action decoding in a safe test window before unattended gameplay.

## Previous predictions and actual action context

The recurrent model now receives the **last 20 actual keyboard/button transitions**, **last 20 actual mouse-movement samples** (deltas and relative ages), **current held keys/buttons**, and the **complete 30-slot keyboard/button and 30-slot mouse predictions from the preceding frame**. Previous predictions are detached from the preceding computation graph and carried separately per session, including into the chronological validation partition. The first step of a session starts with zero previous predictions. This is prediction feedback, not teacher forcing: actual actions and predicted actions remain distinct.

The expanded fusion architecture requires **new checkpoints trained with the updated model**; older checkpoints are incompatible. Play passes its previous raw output tensors back to the worker, and supplies recent AI-executed mouse movements as an initial mouse-history source. It does not yet monitor physical human takeover during Play, so this runtime history is not fully equivalent to recorded training inputs. This limitation should be addressed before treating human-assisted Play as training-equivalent.
