"""Optional per-session speedometer OCR for GameAINet recordings and live MLP play.

A session stores `speed_region.json` with a normalized rectangle and unit.
Missing or unreadable values are represented by (0, 0), NEVER assumed to mean
the vehicle is stationary. This module is shared by macOS and Windows.
"""
from __future__ import annotations

import json
import re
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
    return {"box": [x, y, w, h], "unit": unit}


def read_speed(image, region):
    """Read HUD digits from RGB numpy image; return km/h or None."""
    if region is None:
        return None
    import cv2
    from PIL import Image
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("Speed OCR requires pytesseract and the Tesseract executable") from exc
    height, width = image.shape[:2]
    x, y, w, h = region["box"]
    left, top = int(round(x * width)), int(round(y * height))
    right, bottom = int(round((x+w) * width)), int(round((y+h) * height))
    if right <= left or bottom <= top:
        return None
    crop = np.ascontiguousarray(image[top:bottom, left:right, :3])
    if not crop.size:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    scale = max(2, min(6, int(80 / max(1, gray.shape[0]))))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    attempts = (gray, cv2.bitwise_not(gray),
                cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    for candidate in attempts:
        try:
            raw = pytesseract.image_to_string(Image.fromarray(candidate),
                        config="--psm 7 -c tessedit_char_whitelist=0123456789")
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError("Tesseract executable not found. Install Tesseract and add it to PATH.") from exc
        groups = re.findall(r"\d{1,3}", raw)
        if len(groups) != 1:
            continue
        value = int(groups[0])
        if value > 400:
            continue
        return float(value) * (1.609344 if region["unit"] == "mph" else 1.0)
    return None


def speed_features(value):
    """Speed is scaled to 0..1 at 200 km/h, with a separate validity mask."""
    if value is None or not np.isfinite(value) or value < 0:
        return np.array([0.0, 0.0], dtype=np.float32)
    return np.array([min(float(value), 400.0) / 200.0, 1.0], dtype=np.float32)
