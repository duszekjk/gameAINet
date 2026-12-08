# Training

Install dependencies in a Python environment supported by PyTorch on macOS:

```bash
python3 -m pip install -r training/requirements.txt
```

Open **Training** in GameAINet, choose a recording session directory (containing `frames.csv` and `events.csv`) or a directory of sessions, choose a checkpoint directory, and start training. Set the Python executable to the interpreter in your virtual environment if necessary.

Training emits epoch metrics to the SwiftUI loss charts and saves `latest.pt`, `best.pt`, and `config.json`.

**Current prototype limitations:** the 4096-dimensional recurrent state is initialized to zero per sample; backpropagation through time and autoregressive event decoding are not yet implemented. The 30 slots are trained as parallel future-event predictions. Validation uses a random frame split, which can leak temporally adjacent frames across train/validation; use separate sessions for reliable evaluation in a later version. MobileNet weights are randomly initialized (no pretrained download). The current model may be memory-intensive on MPS; start with batch size 1 or 2.
