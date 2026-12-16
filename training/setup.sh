#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v dot >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    brew install graphviz
  else
    echo "Graphviz is required for Network architecture. Install Homebrew (https://brew.sh), then rerun this script." >&2
    exit 1
  fi
fi
dot -V
if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
else
  PYTHON="${PYTHON:-python3}"
  "$PYTHON" -m venv .venv
  PY=.venv/bin/python
fi
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r training/mlp-requirements.txt
"$PY" -c 'import torch, torchvision, numpy, PIL, ultralytics, cv2, huggingface_hub, onnxruntime, torchview, graphviz; print("PyTorch",torch.__version__,"MPS available:",torch.backends.mps.is_available())'
echo "Ready. Launch with: swift run GameAINet"
