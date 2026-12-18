"""Optional per-session speedometer OCR for GameAINet recordings and live MLP play.

A session stores `speed_region.json` with a normalized rectangle and unit.
Missing or unreadable values are represented by (0, 0), NEVER assumed to mean
the vehicle is stationary. This module is shared by macOS and Windows.
"""
from __future__ import annotations

import json
import re
from threading import local
from concurrent.futures import ThreadPoolExecutor

_ocr_local = local()
_ocr_pool = ThreadPoolExecutor(max_workers=4)
from pathlib import Path

import numpy as np

REGION_FILE = "speed_region.json"


def load_region(session: Path):
    path = Path(session) / REGION_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    box = data.get("box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"{path}: expected normalized box [x, y, width, height]")
    x, y, w, h = (float(value) for value in box)
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1-x and 0 < h <= 1-y):
        raise ValueError(f"{path}: speed region must fit inside the captured image")
    unit = data.get("unit", "km/h")
    if unit not in ("km/h", "mph"):
        raise ValueError(f"{path}: unit must be km/h or mph")
    color = data.get("color")
    if color is not None and not re.fullmatch(r"#[0-9a-fA-F]{6}", str(color)):
        raise ValueError(f"{path}: expected RGB hex color")
    tolerance = int(data.get("tolerance", 60))
    if not 0 <= tolerance <= 255:
        raise ValueError(f"{path}: invalid color tolerance")
    return {"box": [x, y, w, h], "unit": unit, "color": color, "tolerance": tolerance}


OCR_VERSION = "ppocr-onnx-color-v4"


def prepare_crop(image, region):
    """Return original RGB crop and exact recognition input (RGB)."""
    import cv2
    height, width = image.shape[:2]
    x, y, w, h = region["box"]
    left, top = round(x*width), round(y*height)
    right, bottom = round((x+w)*width), round((y+h)*height)
    crop = np.ascontiguousarray(image[top:bottom, left:right, :3])
    if not crop.size:
        return None, None
    color = region.get("color")
    if color:
        target = np.array([int(color[i:i+2],16) for i in (1,3,5)], dtype=np.int16)
        distance = np.max(np.abs(crop.astype(np.int16)-target), axis=2)
        mask = np.where(distance <= region.get("tolerance",60), 0, 255).astype(np.uint8)
        prepared = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    else:
        prepared = crop
    scale = max(1.0, 48 / prepared.shape[0])
    prepared = cv2.resize(prepared, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop, prepared


def recognizer():
    # RapidOCR runs pretrained PaddleOCR recognition weights through ONNX Runtime,
    # avoiding platform-specific PaddlePaddle installations.
    from rapidocr_onnxruntime import RapidOCR
    if not hasattr(_ocr_local, "recognizer"):
        _ocr_local.recognizer = RapidOCR()
    return _ocr_local.recognizer


def read_speed(image, region):
    if region is None:
        return None
    import cv2
    _, prepared = prepare_crop(image, region)
    if prepared is None:
        return None
    result, _ = recognizer()(cv2.cvtColor(prepared, cv2.COLOR_RGB2BGR),
                             use_det=False, use_cls=False, use_rec=True)
    if not result or len(result) != 1:
        return None
    text, confidence = result[0]
    text = str(text).strip()
    if not np.isfinite(float(confidence)) or float(confidence) < 0.50:
        return None
    # Ignore surrounding units, gear indicators and other nonnumeric text.
    # Preserve decimals and select the largest numeric group (e.g. speed vs gear).
    matches = re.findall(r"[0-9]+(?:[.,][0-9]+)?", text)
    if not matches:
        return None
    value = max(float(match.replace(",", ".")) for match in matches) * (1.609344 if region["unit"] == "mph" else 1.0)
    return float(value) if value <= 400 else None


def speed_features(value):
    """Speed is scaled to 0..1 at 200 km/h, with a separate validity mask."""
    if value is None or not np.isfinite(value) or value < 0:
        return np.array([0.0, 0.0], dtype=np.float32)
    return np.array([min(float(value), 400.0) / 200.0, 1.0], dtype=np.float32)


def read_speed_batch(images, regions):
    """Concurrent recognition with independent, persistent OCR engines."""
    return list(_ocr_pool.map(read_speed, images, regions))


class TemporalSpeedFilter:
    """One instance per chronological stream; never share across sessions."""
    def __init__(self):
        self.last = None
        self.pending = []
        self.missing = 0

    def update(self, value):
        if value is None:
            self.pending.clear()
            self.missing += 1
            if self.missing > 2:
                self.last = None
            return self.last
        if self.last is None or abs(value - self.last) <= 20:
            self.last = value
            self.pending.clear()
            self.missing = 0
            return value
        if self.pending and abs(value - self.pending[-1]) > 20:
            self.pending.clear()
        self.pending.append(value)
        if len(self.pending) >= 3:
            self.last = value
            self.pending.clear()
            self.missing = 0
            return value
        return self.last


def correct_speed_sequence(values):
    """Offline correction; interpolate only short bounded gaps."""
    result = list(values)
    last = None
    i = 0
    while i < len(result):
        value = result[i]
        if value is None:
            i += 1
            continue
        if last is None or abs(value - last) <= 20:
            last = value
            i += 1
            continue
        end = i + 1
        while end < len(result) and end < i + 3 and result[end] is not None and abs(result[end] - last) > 20 and abs(result[end] - result[end-1]) <= 20:
            end += 1
        if end - i == 3:
            last = result[end-1]
        else:
            result[i:end] = [None] * (end-i)
        i = end
    i = 0
    while i < len(result):
        if result[i] is not None:
            i += 1
            continue
        start = i
        while i < len(result) and result[i] is None:
            i += 1
        length = i - start
        if start > 0 and i < len(result) and length <= 3:
            left, right = result[start-1], result[i]
            if abs(right-left) <= 20*(length+1):
                for j in range(length):
                    result[start+j] = left + (right-left)*(j+1)/(length+1)
        elif start > 0 and i == len(result) and length <= 2:
            result[start:i] = [result[start-1]] * length
    return result
