# Training

Install dependencies in a Python environment supported by PyTorch on macOS:

```bash
python3 -m pip install -r training/requirements.txt
```

Open **Training** in GameAINet, choose a recording session directory (containing `frames.csv` and `events.csv`) or a directory of sessions, choose a checkpoint directory, and start training. Set the Python executable to the interpreter in your virtual environment if necessary.

Training emits epoch metrics to the SwiftUI loss charts and saves `latest.pt`, `best.pt`, and `config.json`.

The trainer now unrolls the 4096-dimensional recurrent state across configurable contiguous frame sequences (default 8), using truncated backpropagation through time. Both 30-event heads decode autoregressively. Validation holds out whole sessions when possible, or a chronological tail when there is only one session. MobileNet weights remain randomly initialized (no pretrained download). MPS memory requirements can be high: start with batch size 1 or 2 and reduce sequence length if needed. Loss metrics are also persisted in `metrics.csv`.

The model is still an experimental baseline: it has not been validated against a real game session, and autoregressive decoding currently conditions on its previous predicted output rather than teacher forcing. Model checkpoints are not yet integrated with live game control.
