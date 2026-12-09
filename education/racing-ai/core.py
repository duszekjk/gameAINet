"""Deterministic YOLO feature encoding and ten-future-event labels."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

SLOTS = 10
CLASSES = (2, 3, 5, 7, 9)  # COCO car, motorcycle, bus, truck, traffic light
FEATURES_PER_SLOT = len(CLASSES) + 6
FEATURE_COUNT = SLOTS * FEATURES_PER_SLOT
KEYS = ('up', 'down', 'left', 'right')
PLAN_LENGTH = 10


def encode(detections, width: int, height: int) -> np.ndarray:
    """Detections: (class_id, confidence, x1, y1, x2, y2), pixel coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError('Invalid frame dimensions')
    arr = np.zeros((SLOTS, FEATURES_PER_SLOT), dtype=np.float32)
    valid = [d for d in detections if int(d[0]) in CLASSES]
    valid.sort(key=lambda d: (-float(d[1]), int(d[0]), float(d[2]), float(d[3])))
    for i, (cls, conf, x1, y1, x2, y2) in enumerate(valid[:SLOTS]):
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        arr[i, CLASSES.index(int(cls))] = 1.0
        arr[i, len(CLASSES):] = [
            (x1+x2)/(2*width), (y1+y2)/(2*height),
            (x2-x1)/width, (y2-y1)/height,
            float(np.clip(conf, 0, 1)), 1.0
        ]
    return arr.flatten()


def validate_plan(plan):
    """Plan: ten [offset_seconds, key_name, down_boolean, delay_seconds] entries."""
    if len(plan) != PLAN_LENGTH:
        raise ValueError(f'Expected {PLAN_LENGTH} actions')
    normalized = []
    for item in plan:
        if len(item) != 4:
            raise ValueError('Action must be [offset, key, down, delay]')
        offset, key, down, delay = item
        if key not in (*KEYS, 'none') or type(down) is not bool:
            raise ValueError('Unsupported key or key state')
        offset, delay = float(offset), float(delay)
        if not (np.isfinite(offset) and np.isfinite(delay) and
                0 <= offset <= 10 and 0 <= delay <= 10):
            raise ValueError('Invalid timing')
        normalized.append([offset, key, down, delay])
    return sorted(normalized, key=lambda a: a[0])


def build_plan(events, t0, horizon=2.0):
    """Next ten key transitions, padding with 'none' actions."""
    selected = [
        [round(t-t0, 4), key, bool(down), 0.0]
        for t, key, down in events
        if t0 <= t < t0+horizon and key in KEYS
    ][:PLAN_LENGTH]
    for i, event in enumerate(selected):
        next_t = selected[i+1][0] if i+1 < len(selected) else horizon
        event[3] = round(max(0.0, next_t-event[0]), 4)
    while len(selected) < PLAN_LENGTH:
        selected.append([horizon, 'none', False, 0.0])
    return selected


def save_jsonl(path, records):
    with Path(path).open('w', encoding='utf8') as f:
        for record in records:
            f.write(json.dumps(record, separators=(',', ':')) + '\n')
