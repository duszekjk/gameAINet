"""Simple Colab-compatible MLP trainer for ten-action ONNX outputs.

pip install torch onnx numpy
python train_example.py session.jsonl student.onnx
"""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core import FEATURE_COUNT, KEYS, PLAN_LENGTH

KEY_VOCAB = (*KEYS, 'none')


def load(path):
    xs, times, classes, downs = [], [], [], []
    with open(path, encoding='utf8') as f:
        for line in f:
            sample = json.loads(line)
            if (len(sample['features']) != FEATURE_COUNT or
                    len(sample['plan']) != PLAN_LENGTH):
                raise ValueError('Dataset does not match model contract')
            xs.append(sample['features'])
            times.append([a[0] for a in sample['plan']])
            classes.append([KEY_VOCAB.index(a[1]) for a in sample['plan']])
            downs.append([float(a[2]) for a in sample['plan']])
    if not xs:
        raise ValueError('No samples')
    return (
        torch.tensor(np.array(xs), dtype=torch.float32),
        torch.tensor(times, dtype=torch.float32),
        torch.tensor(classes, dtype=torch.long),
        torch.tensor(downs, dtype=torch.float32)
    )


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_COUNT, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, PLAN_LENGTH * 7)
        )

    def forward(self, x):
        return self.net(x).reshape(-1, PLAN_LENGTH, 7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('output')
    p.add_argument('--epochs', type=int, default=10)
    args = p.parse_args()
    torch.manual_seed(7)
    x, t, c, d = load(args.dataset)
    loader = DataLoader(TensorDataset(x, t, c, d), batch_size=64, shuffle=True)
    model = MLP()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        total = 0
        for xb, tb, cb, db in loader:
            out = model(xb)
            active = (cb != len(KEYS)).float()
            time_loss = (
                ((out[:, :, 0] - tb) ** 2 * active).sum() /
                active.sum().clamp(min=1)
            )
            key_loss = nn.functional.cross_entropy(
                out[:, :, 1:6].reshape(-1, 5), cb.flatten()
            )
            down_loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    out[:, :, 6], db, reduction='none'
                ) * active
            ).sum() / active.sum().clamp(min=1)
            loss = time_loss + key_loss + down_loss
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item()
        print(f'Epoch {epoch+1}: loss={total/len(loader):.4f}')
    model.eval()
    torch.onnx.export(
        model, torch.zeros(1, FEATURE_COUNT), args.output,
        input_names=['features'], output_names=['actions'], opset_version=17,
        dynamic_axes={'features': {0: 'batch'}, 'actions': {0: 'batch'}}
    )
    print('Exported', args.output)


if __name__ == '__main__':
    main()
