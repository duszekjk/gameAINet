#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
else
  PYTHON="${PYTHON:-python3}"
  "$PYTHON" -m venv .venv
  PY=.venv/bin/python
fi
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r training/mlp-requirements.txt
"$PY" -c 'import torch, torchvision, numpy, PIL, ultralytics, cv2, huggingface_hub, onnxruntime; print("PyTorch",torch.__version__,"MPS available:",torch.backends.mps.is_available())'
echo "Ready. Launch with: swift run GameAINet"
