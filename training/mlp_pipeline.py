#!/usr/bin/env python3
"""Frozen pretrained YOLO -> cached 15-slot features -> small supervised MLP.

Standalone from the original image/recurrent trainer. No detector training occurs.
The original macOS Recorder's frames.csv held_keys are used as supervised targets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SLOTS = 15
SCHEMA = 1
PRESETS = {
    "bdd11n": ("dronefreak/bdd100k-yolo11n", "best.pt"),
    "bdd11s": ("dronefreak/bdd100k-yolo11s", "best.pt"),
    "carla11s": ("UNIC0RN-Zhu/yolo11s-drive-scene-carla-v1", "best.pt"),
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolo26n": "yolo26n.pt",
}


def announce(kind, **values):
    print(json.dumps({"kind": kind, **values}, allow_nan=False), flush=True)


def detector_source(preset: str, custom: str = ""):
    if preset == "custom":
        if not custom or not Path(custom).is_file():
            raise ValueError("Select an existing, pretrained Ultralytics-compatible .pt file.")
        return str(Path(custom).expanduser().resolve())
    if preset not in PRESETS:
        raise ValueError("Unknown detector preset: " + preset)
    return preset


def load_detector(preset: str, custom: str = ""):
    """Load pretrained weights only. Never invoke YOLO.train()."""
    from ultralytics import YOLO
    source = detector_source(preset, custom)
    weights = PRESETS.get(source, source)
    if isinstance(weights, tuple):
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(repo_id=weights[0], filename=weights[1])
    model = YOLO(weights)
    if model.task not in ("detect", "segment"):
        raise ValueError("This MLP pipeline requires YOLO object bounding boxes.")
    names = model.names
    if isinstance(names, dict):
        names = [str(names[k]) for k in sorted(names)]
    else:
        names = [str(name) for name in names]
    if not names or len(names) > 1024:
        raise ValueError("Invalid class vocabulary in pretrained weights.")
    return model, names


def encode_boxes(detections, width: int, height: int, n_classes: int):
    """Fixed (15, classes + cx, cy, w, h, confidence, valid) float32 table."""
    if width <= 0 or height <= 0 or not 1 <= n_classes <= 1024:
        raise ValueError("Invalid image dimensions or class vocabulary.")
    table = np.zeros((SLOTS, n_classes + 6), np.float32)
    cleaned = []
    for cls, confidence, x1, y1, x2, y2 in detections:
        cls = int(cls)
        values = (confidence, x1, y1, x2, y2)
        if not (0 <= cls < n_classes and all(math.isfinite(float(v)) for v in values)):
            continue
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        x1, x2 = np.clip((x1, x2), 0, width)
        y1, y2 = np.clip((y1, y2), 0, height)
        if x2 <= x1 or y2 <= y1:
            continue
        cleaned.append((cls, float(confidence), x1, y1, x2, y2))
    # Stable confidence-first order; always the same at training and during play.
    cleaned.sort(key=lambda d: (-d[1], d[0], d[2], d[3], d[4], d[5]))
    for slot, (cls, confidence, x1, y1, x2, y2) in enumerate(cleaned[:SLOTS]):
        table[slot, cls] = 1
        table[slot, n_classes:] = (
            (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height,
            float(np.clip(confidence, 0, 1)), 1.0,
        )
    return table.reshape(-1)


def predict_features(model, frame, class_count: int, conf: float, device: str):
    """frame: HxWx3 RGB numpy array; results from Ultralytics are in image pixels."""
    height, width = frame.shape[:2]
    predictions = model.predict(
        source=frame, conf=conf, imgsz=640, device=device, verbose=False
    )
    boxes = []
    if predictions[0].boxes is not None:
        for b in predictions[0].boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            boxes.append((int(b.cls.item()), float(b.conf.item()), x1, y1, x2, y2))
    return encode_boxes(boxes, width, height, class_count)


def sessions_under(directory: Path):
    if (directory / "frames.csv").is_file():
        return [directory]
    return sorted(p for p in directory.iterdir() if p.is_dir() and (p / "frames.csv").is_file())


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def recording_data(root: Path, keys: list[int]):
    """Only original, labeled macOS recordings are accepted; MP4 imports have no labels."""
    result = []
    for session in sessions_under(root):
        if not (session / "events.csv").is_file():
            announce("info", message=f"Skipping unlabeled recording {session.name}")
            continue
        for frame in rows(session / "frames.csv"):
            path = session / frame.get("file", "")
            if not frame.get("file") or not path.is_file():
                continue
            if "held_keys" not in frame:
                raise ValueError(f"{session}/frames.csv has no held_keys column")
            held = {int(k) for k in frame["held_keys"].split(";") if k.strip()}
            target = np.array([int(key in held) for key in keys], dtype=np.float32)
            result.append((session.name, float(frame["t"]), path, target))
    result.sort(key=lambda x: (x[0], x[1]))
    if len(result) < 10:
        raise ValueError("At least ten labeled frames are required (frames.csv + events.csv).")
    return result


def cache_signature(source, frames, preset, custom, conf, keys):
    """Dataset changed? Invalidate only the MLP cache, never original frames."""
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "schema": SCHEMA, "source": str(source.resolve()), "preset": preset,
        "custom": custom, "confidence": conf, "keys": keys
    }, sort_keys=True).encode())
    if custom:
        stat = Path(custom).stat()
        digest.update(str((stat.st_size, stat.st_mtime_ns)).encode())
    for name, t, path, target in frames:
        stat = path.stat()
        digest.update(f"{name}|{t}|{path}|{stat.st_size}|{stat.st_mtime_ns}|{target.tolist()}\n".encode())
    return digest.hexdigest()[:20]


def location(output: Path, signature: str):
    directory = output / "mlp" / "preprocessed"
    return directory / (signature + ".npz"), directory / (signature + ".json")


def choose_device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def prepare(args):
    directory = Path(args.dataset).expanduser()
    if not directory.is_dir():
        raise ValueError("Dataset directory does not exist: " + str(directory))
    output = Path(args.output).expanduser()
    keys = parse_keys(args.keys)
    frames = recording_data(directory, keys)
    signature = cache_signature(directory, frames, args.detector, args.weights, args.confidence, keys)
    cache_file, meta_file = location(output, signature)
    if cache_file.is_file() and meta_file.is_file() and not args.force:
        metadata = json.loads(meta_file.read_text())
        announce("info", message="Reusing preprocessed detection cache", frames=len(frames))
        announce("prepared", cache=str(cache_file), metadata=str(meta_file),
                 features=metadata["feature_count"], frames=len(frames))
        return cache_file, metadata
    announce("info", message="Loading frozen pretrained detector; weights may download once")
    model, classes = load_detector(args.detector, args.weights)
    device = choose_device()
    feature_vectors, labels, groups = [], [], []
    from PIL import Image
    start = time.monotonic()
    for i, (session, _, path, target) in enumerate(frames):
        with Image.open(path) as image:
            frame = np.array(image.convert("RGB"))
        feature_vectors.append(predict_features(model, frame, len(classes), args.confidence, device))
        labels.append(target)
        groups.append(session)
        if i % 25 == 0 or i + 1 == len(frames):
            announce("progress", phase="preprocess", completed=i + 1, total=len(frames),
                     elapsed=round(time.monotonic() - start, 1))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": SCHEMA, "slots": SLOTS, "classes": classes, "keys": keys,
        "detector": args.detector, "weights": args.weights,
        "confidence": args.confidence,
        "feature_count": SLOTS * (len(classes) + 6),
        "frames": len(frames), "signature": signature,
    }
    # Write atomically: a cancelled preprocessing pass must not create a valid cache.
    temporary = cache_file.with_suffix(".partial.npz")
    np.savez_compressed(temporary, x=np.asarray(feature_vectors, dtype=np.float32),
                        y=np.asarray(labels, dtype=np.float32),
                        groups=np.asarray(groups, dtype=str))
    temporary.replace(cache_file)
    meta_file.write_text(json.dumps(metadata, indent=2))
    announce("prepared", cache=str(cache_file), metadata=str(meta_file),
             features=metadata["feature_count"], frames=len(frames))
    return cache_file, metadata


def parse_keys(value):
    keys = [int(x.strip()) for x in value.split(",")]
    if len(keys) != 4 or len(set(keys)) != 4 or not all(0 <= k < 256 for k in keys):
        raise ValueError("Specify four distinct macOS keycodes: accelerate, brake, left, right.")
    return keys


def build_mlp(feature_count: int, hidden: list[int], dropout: float):
    import torch.nn as nn
    layers = []
    previous = feature_count
    for units in hidden:
        layers += [nn.Linear(previous, units), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous = units
    layers.append(nn.Linear(previous, 4))
    return nn.Sequential(*layers)


def train(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    cache_file, metadata = prepare(args)
    with np.load(cache_file, allow_pickle=False) as data:
        x = data["x"].copy()
        y = data["y"].copy()
        groups = data["groups"].copy()
    if x.shape != (len(y), metadata["feature_count"]) or y.shape[1] != 4:
        raise ValueError("Preprocessed dataset has invalid dimensions.")
    # Chronological 90/10 split *within each session*: no random frame leakage.
    train_idx, val_idx = [], []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if len(indices) < 4:
            train_idx.extend(indices.tolist())
            continue
        cut = max(1, min(len(indices) - 1, int(len(indices) * .9)))
        train_idx.extend(indices[:cut].tolist())
        val_idx.extend(indices[cut:].tolist())
    if not train_idx or not val_idx:
        raise ValueError("Need at least one recording of four or more frames for validation.")
    hidden = [int(v) for v in args.hidden.split(",") if v.strip()]
    if not (1 <= len(hidden) <= 6 and all(1 <= n <= 2048 for n in hidden)):
        raise ValueError("Provide 1 to 6 hidden layer sizes, each 1..2048.")
    if not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be in [0,1).")
    torch.manual_seed(7)
    device = torch.device(choose_device())
    model = build_mlp(metadata["feature_count"], hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pos = y[train_idx].sum(axis=0)
    neg = len(train_idx) - pos
    weights = np.minimum(8.0, neg / np.maximum(pos, 1.0)).astype(np.float32)
    weights[pos == 0] = 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=device))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x[train_idx]), torch.from_numpy(y[train_idx])),
        batch_size=args.batch, shuffle=True
    )
    val_x = torch.from_numpy(x[val_idx]).to(device)
    val_y = torch.from_numpy(y[val_idx]).to(device)
    directory = Path(args.output) / "mlp"
    directory.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in loader:
            predictions = model(batch_x.to(device))
            loss = criterion(predictions, batch_y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            validation = criterion(model(val_x), val_y).item()
            accuracy = ((torch.sigmoid(model(val_x)) >= .5) == val_y.bool()).float().mean().item()
        state = {
            "mode": "mlp", "schema": SCHEMA, "model": model.state_dict(),
            "features": metadata, "hidden": hidden, "dropout": args.dropout,
            "epoch": epoch, "validation_loss": validation,
        }
        torch.save(state, directory / "latest.pt")
        if validation < best:
            best = validation
            torch.save(state, directory / "best.pt")
        with (directory / "metrics.csv").open("a" if epoch > 1 else "w") as out:
            writer = csv.writer(out)
            if epoch == 1:
                writer.writerow(("epoch", "train_loss", "val_loss", "val_accuracy"))
            writer.writerow((epoch, sum(losses) / len(losses), validation, accuracy))
        announce("epoch", epoch=epoch, total=args.epochs,
                 train_loss=sum(losses) / len(losses),
                 val_loss=validation, accuracy=accuracy)
    announce("done", message=f"MLP trained. Checkpoints: {directory}/best.pt and latest.pt")


def worker(checkpoint, threshold=0.5):
    """JSON-lines inference worker compatible with macOS PlayController.

    Inputs include an image path; outputs key actions. YOLO is frozen at runtime.
    """
    import torch
    from PIL import Image
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("mode") != "mlp" or state.get("schema") != SCHEMA:
        raise ValueError("Not a compatible MLP checkpoint.")
    metadata = state["features"]
    model = build_mlp(metadata["feature_count"], state["hidden"], state["dropout"])
    model.load_state_dict(state["model"])
    device = choose_device()
    model.to(device).eval()
    detector, classes = load_detector(metadata["detector"], metadata["weights"])
    if classes != metadata["classes"]:
        raise ValueError("YOLO class vocabulary changed since preprocessing.")
    held = set()
    announce("ready", message="MLP + frozen YOLO ready")
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with Image.open(request["image"]) as image:
                frame = np.array(image.convert("RGB"))
            features = predict_features(detector, frame, len(classes),
                                        metadata["confidence"], device)
            with torch.no_grad():
                tensor = torch.from_numpy(features).unsqueeze(0).to(device)
                states = (torch.sigmoid(model(tensor))[0].cpu().numpy() >= threshold)
            # Compare against what the macOS controller actually holds, not
            # against the previous requested state (focus changes can suppress input).
            held = {int(code) for code in request.get("held_keys", [])}
            actions = []
            for code, down in zip(metadata["keys"], states):
                down = bool(down)
                if down != (code in held):
                    actions.append({"kind": "key", "code": int(code),
                                    "down": down, "delay": 0.0})
                    if down:
                        held.add(code)
                    else:
                        held.discard(code)
            announce("prediction", actions=actions)
        except Exception as error:
            announce("error", message=str(error))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "train", "worker"])
    p.add_argument("--dataset", default="")
    p.add_argument("--output", default="")
    p.add_argument("--detector", default="bdd11n", choices=[*PRESETS, "custom"])
    p.add_argument("--weights", default="", help="Custom Ultralytics .pt weights")
    p.add_argument("--confidence", type=float, default=.25)
    p.add_argument("--keys", default="126,125,123,124",
                   help="macOS keycodes for accelerate,brake,left,right")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--hidden", default="256,128")
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.command == "worker":
        if not args.checkpoint:
            p.error("--checkpoint is required")
    elif not args.dataset or not args.output:
        p.error("--dataset and --output are required")
    if not 0 < args.confidence < 1 or args.epochs < 1 or args.batch < 1 or args.lr <= 0:
        p.error("Invalid confidence, epochs, batch size or learning rate")
    try:
        if args.command == "prepare":
            prepare(args)
        elif args.command == "train":
            train(args)
        else:
            worker(args.checkpoint)
    except Exception as error:
        announce("error", message=f"{type(error).__name__}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    cli()
