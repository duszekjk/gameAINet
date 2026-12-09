# Training environment (macOS)

From the repository root, run once:

```bash
git pull
bash training/setup.sh
swift run GameAINet
```

The setup creates a project-local `.venv`, installs PyTorch, torchvision, Pillow and NumPy, and prints whether Apple's MPS GPU backend is available. The Training tab defaults to `.venv/bin/python`; custom interpreters can still be selected.

Select either a session folder containing `frames.csv` and `events.csv`, or its parent folder containing one or two sessions. Choose an output folder for checkpoints and start training.

The prototype uses the first 90% of each session for training and final 10% for validation, carrying forward the recurrent state. It is intentionally not an independent validation benchmark. The TBPTT setting limits **gradient history**, not the lifetime of the recurrent state, which continues through the full recording. Batch size limits concurrently active session streams; sessions currently execute sequentially inside each training chunk.

Outputs: `latest.pt`, `best.pt`, `metrics.csv`, `config.json`. Training has not yet been verified end-to-end on macOS hardware.
