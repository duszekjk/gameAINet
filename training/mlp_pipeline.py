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
SCHEMA = 2
SPEED_FEATURES = 2  # normalized value and validity flag; present only for speed-enabled checkpoints
ROAD_SAMPLE_HEIGHTS = (.58, .56, .54, .52, .50, .48, .46, .44, .42, .40, .38, .36, .34, .32, .30, .28, .26)
ROAD_GEOMETRY_VERSION = 2
ROAD_SAMPLES = len(ROAD_SAMPLE_HEIGHTS)
ROAD_FEATURES = ROAD_SAMPLES * 3  # left, right, valid for each sampled height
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



COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


class YOLOPv2Adapter:
    """Frozen YOLOPv2: object/lane boxes plus a compact road-boundary vector."""
    names = [*COCO_CLASSES, "lane_marking"]

    def __init__(self):
        import torch
        import urllib.request
        location = Path.home() / ".cache" / "gameainet" / "models" / "yolopv2.pt"
        location.parent.mkdir(parents=True, exist_ok=True)
        if not location.is_file():
            announce("info", message="Downloading official YOLOPv2 TorchScript pretrained weights")
            url = "https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt"
            temp = location.with_suffix(".partial")
            try:
                urllib.request.urlretrieve(url, temp)
                temp.replace(location)
            finally:
                temp.unlink(missing_ok=True)
        self.model = torch.jit.load(str(location), map_location="cpu").eval()
        self.device = "cpu"

    def detect(self, frame, conf, device):
        return self.detect_batch([frame], conf, device)[0]

    def _prepare(self, frame):
        import cv2
        import torch
        height, width = frame.shape[:2]
        size = getattr(self, 'benchmark_size', 640)
        ratio = min(size / height, size / width)
        new_w, new_h = round(width * ratio), round(height * ratio)
        dw, dh = size - new_w, size - new_h
        left, top = round(dw / 2 - .1), round(dh / 2 - .1)
        right, bottom = round(dw / 2 + .1), round(dh / 2 + .1)
        resized = cv2.resize(frame, (new_w, new_h))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )
        tensor = torch.from_numpy(
            np.ascontiguousarray(padded.transpose(2, 0, 1))
        ).unsqueeze(0).float().div_(255)
        return tensor, (height, width, ratio, new_w, new_h, left, top, padded.shape[:2])

    def detect_batch(self, frames, conf, device):
        import torch
        prepared = [self._prepare(frame) for frame in frames]
        tensor = torch.cat([item[0] for item in prepared])
        if getattr(self, "_failed_device", None) == device:
            device = "cpu"
        try:
            if device != self.device:
                self.model.to(device)
                self.device = device
            with torch.inference_mode():
                (pred, anchors), drivable, lane = self.model(tensor.to(self.device))
        except RuntimeError as exc:
            if len(frames) > 1:
                mid = len(frames)//2
                return self.detect_batch(frames[:mid], conf, device) + self.detect_batch(frames[mid:], conf, device)
            if device == "cpu":
                raise
            announce("info", message=f"YOLOPv2 falling back to CPU: {exc}")
            self._failed_device = device
            self.model.to("cpu")
            self.device = "cpu"
            return self.detect_batch(frames, conf, "cpu")
        return [self._decode([p[i:i+1] for p in pred], anchors,
                             drivable[i:i+1], lane[i:i+1], conf, item[1])
                for i, item in enumerate(prepared)]

    def _decode(self, pred, anchors, drivable, lane, conf, geometry):
        import cv2
        import torch
        import torchvision
        from torch.nn import functional as F
        height, width, ratio, new_w, new_h, left, top, padded_shape = geometry
        decoded = []
        for i, stride in enumerate((8, 16, 32)):
            bs, _, ny, nx = pred[i].shape
            raw = pred[i].reshape(bs, 3, 85, ny, nx).permute(0, 1, 3, 4, 2)
            activated = raw.sigmoid()
            ys, xs = torch.meshgrid(
                torch.arange(ny, device=raw.device),
                torch.arange(nx, device=raw.device),
                indexing="ij"
            )
            grid = torch.stack((xs, ys), -1)
            xy = (activated[..., :2] * 2 - .5 + grid) * stride
            wh = (activated[..., 2:4] * 2).square() * anchors[i]
            decoded.append(torch.cat((xy, wh, activated[..., 4:]), -1).reshape(bs, -1, 85))
        raw_boxes = torch.cat(decoded, 1)[0].float().cpu()
        raw_boxes = raw_boxes[raw_boxes[:, 4] > conf]
        detections = []
        if len(raw_boxes):
            class_scores, classes = raw_boxes[:, 5:].max(1)
            scores = raw_boxes[:, 4] * class_scores
            keep = scores >= conf
            raw_boxes, scores, classes = raw_boxes[keep], scores[keep], classes[keep]
            if len(scores):
                xy = raw_boxes[:, :2]
                wh = raw_boxes[:, 2:4]
                coords = torch.cat((xy - wh / 2, xy + wh / 2), 1)
                selected = torchvision.ops.nms(
                    coords + classes[:, None] * 4096, scores, 0.45
                )[:100]
                for i in selected.tolist():
                    x1, y1, x2, y2 = coords[i].tolist()
                    detections.append((
                        int(classes[i]), float(scores[i]),
                        (x1 - left) / ratio, (y1 - top) / ratio,
                        (x2 - left) / ratio, (y2 - top) / ratio
                    ))

        def project_mask(mask):
            mask = F.interpolate(
                mask.float(), size=padded_shape, mode="bilinear",
                align_corners=False
            )[0]
            return mask[:, top:top + new_h, left:left + new_w]

        area = project_mask(drivable).argmax(dim=0).cpu().numpy() == 1
        lane_prob = project_mask(lane)[0]
        if lane_prob.min() < 0 or lane_prob.max() > 1:
            lane_prob = lane_prob.sigmoid()
        lines = lane_prob.cpu().numpy() >= .5
        self.last_mask = cv2.resize(area.astype("uint8"), (width, height), interpolation=cv2.INTER_NEAREST)
        if getattr(self,"preview_masks",None) is not None:
            self.preview_masks.append(self.last_mask)
        road_features = road_boundaries(self.last_mask, detections)
        for class_id, mask in ((80, lines),):
            full = cv2.resize(mask.astype("uint8"), (width, height),
                              interpolation=cv2.INTER_NEAREST)
            n, _, stats, _ = cv2.connectedComponentsWithStats(full, 8)
            min_pixels = max(8, int(width * height * 0.00005))
            components = sorted(
                (stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_pixels),
                key=lambda v: -v[cv2.CC_STAT_AREA]
            )[:SLOTS]
            for x, y, w, h, area_pixels in components:
                detections.append((class_id, 0.75, x, y, x + w, y + h))
        return detections, road_features


class PIDNetAdapter:
    """YOLO11n objects plus pretrained PIDNet-S Cityscapes road segmentation."""
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        announce("info", message="Loading PIDNet-S; pretrained weights download on first use")
        path = hf_hub_download("qualcomm/PidNet", "PidNet.onnx",
                               revision="c3bd7c430aa38a95f8edb4247a174cf3861d837f")
        providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(path, providers=providers)
        self.input = self.session.get_inputs()[0]
        from concurrent.futures import ThreadPoolExecutor
        self.branches = ThreadPoolExecutor(max_workers=2)
        self.segment_pool = ThreadPoolExecutor(max_workers=4)
        announce("info", message=f"PIDNet input {self.input.shape}; providers {self.session.get_providers()}")
        self.objects = YOLO("yolo11n.pt")
        self.names = [str(self.objects.names[k]) for k in sorted(self.objects.names)]

    def segment_tensor(self, frame):
        import cv2
        shape = self.input.shape
        nhwc = shape[-1] == 3
        h, w = (shape[1:3] if nhwc else shape[2:4])
        h = h if isinstance(h, int) else getattr(self, 'benchmark_size', 256)
        w = w if isinstance(w, int) else getattr(self, 'benchmark_size', 256)
        self.segment_resolution = (h,w)
        image = cv2.resize(frame, (w,h)).astype(np.float32) / 255.
        return image if nhwc else image.transpose(2,0,1)

    def segment_group(self, frames):
        import cv2
        tensor = np.ascontiguousarray(np.stack([self.segment_tensor(f) for f in frames]))
        result = np.asarray(self.session.run(None, {self.input.name: tensor})[0])
        if result.ndim == 4 and result.shape[1] == 19:
            labels = result.argmax(axis=1)
        elif result.ndim == 4 and result.shape[-1] == 19:
            labels = result.argmax(axis=-1)
        elif result.ndim == 4 and result.shape[1] == 1:
            labels = result[:,0]
        elif result.ndim == 4 and result.shape[-1] == 1:
            labels = result[:,:,:,0]
        elif result.ndim == 3:
            labels = result
        elif result.ndim == 2 and len(frames) == 1:
            labels = result[None]
        else:
            raise ValueError(f"Unexpected PIDNet output: {result.shape}")
        if labels.ndim != 3 or len(labels) != len(frames):
            raise ValueError(f"Unexpected PIDNet batch output: {labels.shape}")
        return [cv2.resize((label == 0).astype(np.uint8),
                           (frame.shape[1],frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                for frame,label in zip(frames,labels)]

    def segment_batch(self, frames):
        fixed = self.input.shape[0]
        if len(frames) == 1 and (not isinstance(fixed,int) or fixed == 1):
            return self.segment_group(frames)
        size = fixed if isinstance(fixed,int) else 16
        groups = [frames[i:i+size] for i in range(0,len(frames),size)]
        def run(group):
            padded = group + [group[-1]]*(size-len(group)) if isinstance(fixed,int) else group
            return self.segment_group(padded)[:len(group)]
        return [mask for group in self.segment_pool.map(run,groups) for mask in group]

    def object_batch(self, frames, conf, device):
        predictions = self.objects.predict(source=[f[:,:,::-1].copy() for f in frames],
                                           conf=conf, imgsz=getattr(self, 'benchmark_object_size', 256), rect=False, device=device,
                                           verbose=False, batch=len(frames))
        if len(predictions) != len(frames):
            raise RuntimeError("Unexpected YOLO batch length")
        return [[(int(k),float(s),*xy) for k,s,xy in zip(
            p.boxes.cls.cpu().tolist(), p.boxes.conf.cpu().tolist(),
            p.boxes.xyxy.cpu().tolist())] if p.boxes is not None else []
            for p in predictions]

    def detect_batch(self, frames, conf, device):
        objects = self.branches.submit(self.object_batch, frames, conf, device)
        masks = self.branches.submit(self.segment_batch, frames)
        boxes = objects.result()
        resolved = masks.result()
        self.last_mask = resolved[-1]
        if getattr(self,"preview_masks",None) is not None:
            self.preview_masks.extend(resolved)
        return [(b, road_boundaries(m, b)) for b,m in zip(boxes,resolved)]

    def detect(self, frame, conf, device):
        return self.detect_batch([frame], conf, device)[0]



def bundled_semantic_weights():
    path = Path(__file__).resolve().parents[1] / "models" / "yolo26s-sem-driving-v1.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Bundled driving model missing: {path}")
    return path


def bundled_semantic_hash():
    return hashlib.sha256(bundled_semantic_weights().read_bytes()).hexdigest()


class YOLO26RoadAdapter:
    """Benchmark-selected semantic road/car union plus independent COCO detection."""
    def __init__(self, semantic_weights="yolo26s-sem.pt"):
        from ultralytics import YOLO
        from concurrent.futures import ThreadPoolExecutor
        self.semantic = YOLO(str(semantic_weights), task="semantic")
        self.objects = YOLO("yolo26n.pt", task="detect")
        self.names = [str(self.objects.names[i]) for i in range(len(self.objects.names))]
        self.pool = ThreadPoolExecutor(max_workers=1)

    def object_batch(self, frames, conf, device):
        results = self.objects.predict([np.ascontiguousarray(f[:,:,::-1]) for f in frames],
                                       imgsz=512, rect=False, conf=conf, device=device, verbose=False)
        return [[(int(k),float(s),*map(float,xy)) for xy,k,s in zip(
            r.boxes.xyxy.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy())] for r in results]

    def segment_batch(self, frames, device):
        import cv2
        inputs = [np.ascontiguousarray(cv2.resize(f,(256,256),
                  interpolation=cv2.INTER_AREA if min(f.shape[:2])>=256 else cv2.INTER_LINEAR)[:,:,::-1]) for f in frames]
        results = self.semantic.predict(inputs,imgsz=256,rect=False,device=device,verbose=False)
        masks = []
        for f,r in zip(frames,results):
            if r.names[0] != "road" or r.names[13] != "car":
                raise RuntimeError("Unexpected semantic vocabulary")
            labels = r.semantic_mask.data.detach().cpu().numpy()
            if labels.shape != (256,256):
                raise RuntimeError(f"Unexpected semantic mask shape: {labels.shape}")
            masks.append(cv2.resize(((labels==0)|(labels==13)).astype(np.uint8),
                                    (f.shape[1],f.shape[0]),interpolation=cv2.INTER_NEAREST))
        return masks

    def detect_batch(self, frames, conf, device):
        output = []
        # Bound activation memory while overlapping the two independent models.
        for start in range(0,len(frames),16):
            chunk = frames[start:start+16]
            future = self.pool.submit(self.object_batch,chunk,conf,device)
            try:
                masks = self.segment_batch(chunk,device)
            finally:
                boxes = future.result()
            if len(masks)!=len(chunk) or len(boxes)!=len(chunk):
                raise RuntimeError("Incomplete YOLO26 batch")
            if getattr(self,"preview_masks",None) is not None:
                self.preview_masks.extend(masks)
            output.extend((b,road_boundaries(m,b)) for m,b in zip(masks,boxes))
        return output

    def detect(self, frame, conf, device):
        return self.detect_batch([frame],conf,device)[0]


def load_detector(preset: str, custom: str = ""):
    if preset in ("yolo26road", "yolo26roadft"):
        instance = YOLO26RoadAdapter(bundled_semantic_weights() if preset == "yolo26roadft" else "yolo26s-sem.pt")
        return instance, instance.names
    if preset == "pidnet":
        instance = PIDNetAdapter()
        return instance, instance.names
    """Load pretrained weights only. Never invoke YOLO.train()."""
    if preset == "yolopv2":
        instance = YOLOPv2Adapter()
        return instance, instance.names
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


def road_boundaries(mask, detections=()):
    """Fixed image-space sections with ego-occlusion rejection and curve continuity."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not all(binary.shape):
        raise ValueError("Expected a nonempty 2D drivable-area mask.")
    height, width = binary.shape
    values = np.zeros((ROAD_SAMPLES, 3), dtype=np.float32)
    # Large central foreground vehicle, independent of exact vehicle class.
    ego = [box for box in detections if int(box[0]) in (2, 3, 5, 7)
           and box[4] - box[2] >= .20 * width
           and box[5] >= .78 * height
           and box[2] <= .60 * width and box[4] >= .40 * width
           and box[3] >= .35 * height]
    ego_top = min((box[3] for box in ego), default=height)
    previous = None
    for i, fraction in enumerate(ROAD_SAMPLE_HEIGHTS):
        y = min(height - 1, round((height - 1) * fraction))
        if y >= ego_top - .015 * height:
            continue
        # Majority across a narrow vertical band suppresses isolated mask noise.
        radius = max(1, round(height * .004))
        band = binary[max(0, y-radius):min(height, y+radius+1)]
        xs = np.flatnonzero(band.mean(axis=0) >= .5)
        if not len(xs):
            continue
        splits = np.flatnonzero(np.diff(xs) > max(1, round(width * .008)))
        starts = np.r_[0, splits + 1]
        ends = np.r_[splits, len(xs) - 1]
        candidates = [(int(xs[a]), int(xs[b])) for a, b in zip(starts, ends)
                      if xs[b] - xs[a] >= max(2, width * .015)]
        if not candidates:
            continue
        center = (width - 1) / 2 if previous is None else sum(previous) / 2
        def score(span):
            left, right = span
            overlap = 0 if previous is None else max(0, min(right, previous[1]) - max(left, previous[0]))
            distance = abs((left + right) / 2 - center)
            return (overlap + .35 * (right-left) - .55 * distance)
        left, right = max(candidates, key=score)
        previous = (left, right)
        values[i] = (left / width, (right + 1) / width, 1)
    return values.reshape(-1)


def compact_features(features, full_class_count, active_class_ids, road=False):
    """Drop globally unused one-hot channels; keep geometry and road shape."""
    features = np.asarray(features, dtype=np.float32)
    size = SLOTS * (full_class_count + 6)
    if features.shape[-1] != size + (ROAD_FEATURES if road else 0):
        raise ValueError("Incorrect full detector feature width.")
    boxes = features[..., :size].reshape(*features.shape[:-1], SLOTS, full_class_count + 6)
    indices = list(active_class_ids)
    reduced = np.concatenate((boxes[..., indices], boxes[..., full_class_count:]), axis=-1)
    # Unknown classes must not consume live slots or appear as valid unclassified boxes.
    # Compact known boxes to the front, preserving the original confidence order.
    known = reduced[..., :len(indices)].sum(axis=-1) > 0
    reduced = np.where(known[..., None], reduced, 0)
    if reduced.ndim == 2:
        ordered = np.zeros_like(reduced)
        valid = reduced[known]
        ordered[:len(valid)] = valid
        reduced = ordered
    else:
        for i in np.ndindex(reduced.shape[:-2]):
            valid = reduced[i][known[i]].copy()
            reduced[i] = 0
            reduced[i][:len(valid)] = valid
    result = reduced.reshape(*features.shape[:-1], -1)
    if road:
        result = np.concatenate((result, features[..., size:]), axis=-1)
    return result.astype(np.float32, copy=False)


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
    if isinstance(model, (YOLOPv2Adapter, PIDNetAdapter, YOLO26RoadAdapter)):
        detections, road = model.detect(frame, conf, device)
        return np.concatenate((
            encode_boxes(detections, width, height, class_count), road
        ))
    # Ultralytics treats numpy sources as BGR and converts them to RGB internally.
    # Our input is PIL-decoded RGB; pass BGR to avoid swapping the channels twice.
    predictions = model.predict(
        source=frame[:, :, ::-1].copy(), conf=conf, imgsz=640,
        device=device, verbose=False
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
    return sorted(p.parent for p in directory.rglob("frames.csv"))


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
        frames = sorted(rows(session / "frames.csv"), key=lambda row: float(row["t"]))
        for frame, following in zip(frames, frames[1:]):
            path = session / frame.get("file", "")
            next_path = session / following.get("file", "")
            if not frame.get("file") or not following.get("file") or not path.is_file() or not next_path.is_file():
                continue
            if float(following["t"]) <= float(frame["t"]):
                continue
            if "held_keys" not in following:
                raise ValueError(f"{session}/frames.csv has no held_keys column")
            held = {int(k) for k in (following["held_keys"] or "").replace("|", ";").split(";") if k.strip()}
            target = np.array([int(key in held) for key in keys], dtype=np.float32)
            # Input is the current screenshot; supervision is the next recorded state.
            result.append((str(session.relative_to(root)), float(frame["t"]), path, target))
    result.sort(key=lambda x: (x[0], x[1]))
    if len(result) < 10:
        raise ValueError("At least ten labeled frames are required (frames.csv + events.csv).")
    if not any(target.any() for _, _, _, target in result):
        raise ValueError(
            "No held driving keys found. Verify keyboard capture and the selected macOS "
            "keycodes (default arrows: 126,125,123,124)."
        )
    return result


def cache_signature(source, frames, preset, custom, conf, keys):
    from speed_ocr import load_region, OCR_VERSION
    """Dataset changed? Invalidate only the MLP cache, never original frames."""
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "schema": SCHEMA, "group_schema": 3, "source": str(source.resolve()), "preset": preset,
        "custom": custom, "confidence": conf, "keys": keys
    }, sort_keys=True).encode())
    if preset in ("yolopv2", "pidnet", "yolo26road", "yolo26roadft"):
        digest.update(repr((ROAD_GEOMETRY_VERSION, ROAD_SAMPLE_HEIGHTS)).encode())
    if preset == "yolo26road":
        digest.update(b"yolo26s-sem256-union-yolo26n512-v1")
    if preset == "yolo26roadft":
        digest.update(b"yolo26s-sem256-union-yolo26n512-v1")
        digest.update(bundled_semantic_hash().encode())
    if preset == "pidnet":
        digest.update(b"pidnet-parallel-yolo256-v1")
    if custom:
        stat = Path(custom).stat()
        digest.update(str((stat.st_size, stat.st_mtime_ns)).encode())
    regions = {path.parent.parent: load_region(path.parent.parent) for _, _, path, _ in frames}
    if any(region is not None for region in regions.values()):
        digest.update(OCR_VERSION.encode())
    for session, region in sorted(regions.items()):
        digest.update(str(session).encode())
        digest.update(json.dumps(region, sort_keys=True).encode() if region else b"no-speed-region")
    for name, t, path, target in frames:
        stat = path.stat()
        digest.update(f"{name}|{t}|{path}|{stat.st_size}|{stat.st_mtime_ns}|{target.tolist()}\n".encode())
    return digest.hexdigest()[:20]


def location(output: Path, signature: str):
    directory = output / "mlp" / "preprocessed"
    return directory / (signature + ".npz"), directory / (signature + ".json")


def choose_device():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def save_detection_preview(frame, vector, classes, path, speed_pair=None, show_speed=False, road_mask=None, road_label="Road mask"):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(frame)
    if road_mask is not None:
        mask = Image.fromarray(np.asarray(road_mask, dtype=np.uint8)*255).resize(image.size, Image.Resampling.NEAREST)
        image = Image.composite(Image.blend(image, Image.new("RGB", image.size, (35,105,255)), .30), image, mask)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(16, width//65))
    except OSError:
        font = ImageFont.load_default(size=max(16, width//65))
    count = len(classes)
    size = SLOTS * (count + 6)
    for row in vector[:size].reshape(SLOTS, count + 6):
        cx, cy, w, h, confidence, valid = row[count:]
        if not valid:
            continue
        label = f"{classes[int(row[:count].argmax())]} {confidence:.0%}"
        x1, y1 = int((cx-w/2)*width), int((cy-h/2)*height)
        x2, y2 = int((cx+w/2)*width), int((cy+h/2)*height)
        draw.rectangle((x1,y1,x2,y2), outline="#00ff80", width=max(2,width//500))
        tx, ty = max(0,x1), max(0,y1-max(20,width//50))
        bounds = draw.textbbox((tx,ty),label,font=font)
        draw.rectangle(bounds, fill="black")
        draw.text((tx,ty),label,fill="white",font=font)
    if len(vector) == size + ROAD_FEATURES:
        for fraction, (left,right,valid) in zip(ROAD_SAMPLE_HEIGHTS,vector[size:].reshape(-1,3)):
            if valid:
                y = round((height-1)*fraction)
                draw.line((left*width,y,right*width,y),fill="#00d9ff",width=max(2,width//400))
                for x in (left*width,right*width):
                    draw.ellipse((x-4,y-4,x+4,y+4),fill="#00d9ff")
    if show_speed:
        label = "Speed: unavailable (OCR)" if speed_pair is None or speed_pair[1] <= 0.5 else f"Speed: {float(speed_pair[0])*200:.1f} km/h"
        if speed_pair is None:
            label = "Speed: disabled"
        bounds = draw.textbbox((8, 8), label, font=font)
        draw.rectangle((4, 4, bounds[2]+5, bounds[3]+5), fill="black")
        draw.text((8, 8), label, fill="white", font=font)
    if road_mask is not None:
        legend = road_label + " (blue) | Objects (green) | Road samples (cyan)"
        bounds = draw.textbbox((8, 0), legend, font=font)
        y = max(0, height - (bounds[3]-bounds[1]) - 14)
        draw.rectangle((4,y,width-4,height),fill="black")
        draw.text((8,y),legend,fill="white",font=font)
    path.parent.mkdir(parents=True,exist_ok=True)
    image.thumbnail((1920,1920))
    image.save(path,quality=90)

def balanced_mlp_indices(indices, labels, seed):
    """Undersample multilabel controls, including idle, without duplication."""
    indices=np.asarray(indices,dtype=np.int64)
    active=labels[indices].astype(bool)
    active=np.column_stack((active,~active.any(axis=1)))
    counts=active.sum(axis=0)
    present=counts>0
    cap=int(counts[np.r_[present[:4], np.zeros(len(counts)-5,dtype=bool), present[-1]]].min())
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(indices))
    # Prioritize combinations containing scarce controls.
    rarity=np.min(np.where(active,counts[None,:],np.inf),axis=1)
    order=order[np.argsort(rarity[order],kind="stable")]
    used=np.zeros(active.shape[1],dtype=np.int64)
    selected=[]
    for i in order:
        mask=active[i]
        if np.all(used[mask]<cap) or (active.shape[1] > 5 and mask[4]):
            selected.append(indices[i])
            used[mask]+=1
    rng.shuffle(selected)
    return selected,used,cap


def calibrate_key_thresholds(probabilities, labels):
    """Exact per-key F1 maximization, grouping tied probabilities."""
    thresholds=[]
    for p,y in zip(probabilities.T,labels.T):
        y=y.astype(bool)
        if not y.any():
            thresholds.append(1.000001)
            continue
        order=np.argsort(-p,kind="stable")
        scores=p[order]
        tp=np.cumsum(y[order])
        ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
        f1=2*tp[ends]/(ends+1+y.sum())
        best=ends[int(np.argmax(f1))]
        thresholds.append(float(scores[best]))
    return thresholds


def epoch_prediction_preview(directory, epoch, samples, model, x, y, metadata, device, decode):
    import torch
    from PIL import Image, ImageDraw, ImageFont
    folder = directory / "prediction_previews"
    folder.mkdir(parents=True, exist_ok=True)
    width, height = 640, 455
    sheet = Image.new("RGB", (width*2, height*((len(samples)+1)//2)), "#17191d")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    names = {126:"Up",125:"Down",123:"Left",124:"Right",13:"W",0:"A",1:"S",2:"D",34:"I",40:"K",38:"J",37:"L",49:"Space"}
    active = metadata["active_class_ids"]
    classes = metadata["classes"]
    n = len(active)
    with torch.no_grad():
        predictions = decode(model(torch.from_numpy(x[[i for _,i,_ in samples]]).to(device))).cpu().numpy()
    for j, ((phase,index,path), predicted) in enumerate(zip(samples,predictions)):
        compact = x[index][:metadata.get("detector_feature_count", metadata["feature_count"])]
        slots = compact[:SLOTS*(n+6)].reshape(SLOTS,n+6)
        full = np.zeros((SLOTS,len(classes)+6),dtype=np.float32)
        full[:,active] = slots[:,:n]
        full[:,len(classes):] = slots[:,n:]
        vector = np.concatenate((full.reshape(-1),compact[SLOTS*(n+6):]))
        annotated = folder / f"sample_{j}.jpg"
        with Image.open(path) as image:
            save_detection_preview(np.array(image.convert("RGB")),vector,classes,annotated)
        ox,oy = (j%2)*width,(j//2)*height
        with Image.open(annotated) as image:
            image.thumbnail((width-20, height-125))
            sheet.paste(image,(ox+(width-image.width)//2,oy+55))
        draw.text((ox+10,oy+5),f"{phase} | Epoch {epoch} | Frame {index}",fill="white",font=font)
        speed_label = "Speed input: disabled"
        if metadata.get("speed_features", 0) == 2:
            offset = metadata["detector_feature_count"]
            value, valid = x[index][offset:offset+2]
            speed_label = f"Speed input: {value*200:.1f} km/h" if valid > 0.5 else "Speed input: unavailable (OCR)"
        draw.text((ox+10,oy+29),speed_label,fill="white",font=font)
        for k, (code,actual,pred) in enumerate(zip(metadata["keys"],y[index],predicted)):
            cell_width=(width-20)//len(metadata["keys"])
            left=ox+10+k*cell_width
            color="#2b8a57" if bool(actual)==bool(pred) else "#b54a48"
            draw.rounded_rectangle((left,oy+height-65,left+cell_width-5,oy+height-8),radius=6,fill=color)
            draw.text((left+6,oy+height-63),names.get(code,str(code)),fill="white",font=font)
            draw.text((left+6,oy+height-35),f"GT:{int(actual)}  AI:{int(pred)}",fill="white",font=font)
    path = folder / f"epoch_{epoch:05d}.jpg"
    sheet.save(path,quality=90)
    return path


def write_speed_quality(frames, pairs, regions):
    counts = {}
    for item, pair in zip(frames, pairs):
        session = item[2].parent.parent
        if regions.get(session) is None:
            continue
        count = counts.setdefault(session, [0, 0])
        count[0] += 1
        count[1] += int(bool(pair[1]))
    for session, (total, valid) in counts.items():
        path = session / "speed_quality.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"total": total, "valid": valid, "needs_correction": valid * 2 < total}), encoding="utf-8")
        temporary.replace(path)


def prepare(args):
    directory = Path(args.dataset).expanduser()
    if not directory.is_dir():
        raise ValueError("Dataset directory does not exist: " + str(directory))
    output = Path(args.output).expanduser()
    keys = parse_keys(args.keys)
    frames = recording_data(directory, keys)
    signature = cache_signature(directory, frames, args.detector, args.weights, args.confidence, keys)
    cache_file, meta_file = location(output, signature)
    from speed_ocr import load_region, read_speed, speed_features
    regions = {p.parent.parent: load_region(p.parent.parent) for _, _, p, _ in frames}
    uses_speed = any(region is not None for region in regions.values())
    preview_dir = cache_file.parent / (signature + "_previews_road_v2")
    preview_indices = set(np.linspace(0, len(frames)-1, min(24,len(frames)), dtype=int).tolist())
    if cache_file.is_file() and meta_file.is_file() and not args.force:
        metadata = json.loads(meta_file.read_text())
        metadata.setdefault("detector_feature_count", metadata["feature_count"])
        metadata.setdefault("speed_features", 0)
        announce("info", message="Reusing preprocessed detection cache", frames=len(frames))
        # Quality is persisted from raw OCR during fresh preprocessing.
        # Older caches have no previews: reconstruct the original class channels
        # from compact features, without running the detector again.
        if {p.name for p in preview_dir.glob("*.jpg")} != {f"{i:08d}.jpg" for i in preview_indices}:
            for stale in preview_dir.glob("*.jpg"):
                if stale.name not in {f"{i:08d}.jpg" for i in preview_indices}:
                    stale.unlink()
            from PIL import Image
            classes = metadata["classes"]
            road_model = None
            if args.detector in ("yolopv2","pidnet","yolo26road","yolo26roadft"):
                road_model, _ = load_detector(args.detector,args.weights)
            active = metadata["active_class_ids"]
            count = len(classes)
            with np.load(cache_file, allow_pickle=False) as data:
                cached_x = data["x"]
                for index in sorted(preview_indices):
                    compact = cached_x[index][:metadata["detector_feature_count"]]
                    speed_pair = cached_x[index][metadata["detector_feature_count"]:][:2] if metadata["speed_features"] == 2 else None
                    n = len(active)
                    slots = compact[:SLOTS*(n+6)].reshape(SLOTS,n+6)
                    full = np.zeros((SLOTS,count+6),dtype=np.float32)
                    full[:,active] = slots[:,:n]
                    full[:,count:] = slots[:,n:]
                    vector = np.concatenate((full.reshape(-1),compact[SLOTS*(n+6):]))
                    with Image.open(frames[index][2]) as image:
                        rgb = np.array(image.convert("RGB"))
                        mask = None
                        if road_model is not None:
                            road_model.preview_masks = []
                            road_model.detect_batch([rgb],args.confidence,choose_device())
                            mask = road_model.preview_masks[0]
                            road_model.preview_masks = None
                        save_detection_preview(rgb,vector,classes,preview_dir/f"{index:08d}.jpg",speed_pair=speed_pair,show_speed=True,road_mask=mask,road_label="Road + car mask" if args.detector in ("yolo26road","yolo26roadft") else "Road mask")
        for path in sorted(preview_dir.glob("*.jpg")):
            announce("preview", path=str(path.resolve()))
        announce("prepared", cache=str(cache_file), metadata=str(meta_file),
                 features=metadata["feature_count"], frames=len(frames))
        return cache_file, metadata
    announce("info", message="Loading frozen pretrained detector; weights may download once")
    model, classes = load_detector(args.detector, args.weights)
    device = choose_device()
    feature_vectors, labels, groups, speed_vectors = [], [], [], []
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    def decode(item):
        with Image.open(item[2]) as image:
            return np.array(image.convert("RGB"))
    workers = args.workers
    batch_size = args.detect_batch
    start = time.monotonic()
    announce("info", message=f"YOLO preprocessing: {workers} image workers, batch {batch_size}, device {device}")
    # Bound decoded images in memory; overlap the next batch's loading with inference.
    def read_batch_speed(chunk, images):
        from speed_ocr import read_speed_batch
        return [speed_features(value) for value in read_speed_batch(images, [regions[item[2].parent.parent] for item in chunk])]
    with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as ocr_pool:
        pending = [pool.submit(decode, item) for item in frames[:batch_size]]
        for offset in range(0, len(frames), batch_size):
            chunk = frames[offset:offset + batch_size]
            images = [f.result() for f in pending]
            pending = [pool.submit(decode, item) for item in frames[offset + batch_size:offset + 2 * batch_size]]
            speed_future = ocr_pool.submit(read_batch_speed, chunk, images) if uses_speed else None
            masks = None
            if isinstance(model, (YOLOPv2Adapter, PIDNetAdapter, YOLO26RoadAdapter)):
                model.preview_masks = [] if any(offset+j in preview_indices for j in range(len(images))) else None
                results = model.detect_batch(images, args.confidence, device)
                masks = model.preview_masks
                model.preview_masks = None
                vectors = [np.concatenate((encode_boxes(boxes, image.shape[1], image.shape[0], len(classes)), road))
                           for image, (boxes, road) in zip(images, results)]
            else:
                predictions = model.predict(source=[image[:, :, ::-1].copy() for image in images],
                                            conf=args.confidence, imgsz=640, device=device, verbose=False,
                                            batch=len(images))
                if len(predictions) != len(images):
                    raise RuntimeError("YOLO returned an unexpected number of results")
                vectors = []
                for image, result in zip(images, predictions):
                    height, width = image.shape[:2]
                    boxes = []
                    if result.boxes is not None:
                        xyxy = result.boxes.xyxy.cpu().tolist()
                        ids = result.boxes.cls.cpu().tolist()
                        scores = result.boxes.conf.cpu().tolist()
                        boxes = [(int(k), float(s), *coords) for k, s, coords in zip(ids, scores, xyxy)]
                    vectors.append(encode_boxes(boxes, width, height, len(classes)))
            batch_speeds = speed_future.result() if speed_future is not None else [None]*len(images)
            for j, (image, vector) in enumerate(zip(images,vectors)):
                index = offset+j
                if index in preview_indices:
                    path = preview_dir / f"{index:08d}.jpg"
                    save_detection_preview(image,vector,classes,path,speed_pair=batch_speeds[j],show_speed=True,road_mask=masks[j] if masks is not None else None,road_label="Road + car mask" if args.detector in ("yolo26road","yolo26roadft") else "Road mask")
                    announce("preview",path=str(path.resolve()))
            feature_vectors.extend(vectors)
            if speed_future is not None:
                speed_vectors.extend(batch_speeds)
            labels.extend(item[3] for item in chunk)
            groups.extend(item[0] for item in chunk)
            completed = offset + len(chunk)
            elapsed = max(time.monotonic() - start, .001)
            announce("progress", phase="preprocess", completed=completed, total=len(frames),
                     elapsed=round(elapsed, 1), fps=round(completed / elapsed, 2))
    # Persist frame-aligned OCR readings for diagnostics without changing frames.csv.
    # The MLP still consumes the same values through the feature cache.
    if uses_speed:
        write_speed_quality(frames, speed_vectors, regions)
        import csv as _csv
        by_session = {}
        for item, speed_pair in zip(frames, speed_vectors):
            by_session.setdefault(item[2].parent.parent, []).append((
                item[2].relative_to(item[2].parent.parent).as_posix(), item[1], speed_pair))
        for session, readings in by_session.items():
            temporary_csv = session / "speed.csv.tmp"
            with temporary_csv.open("w", newline="", encoding="utf-8") as file:
                writer = _csv.writer(file)
                writer.writerow(("file", "t", "speed_kmh", "valid"))
                for filename, t, pair in readings:
                    writer.writerow((filename, t, round(float(pair[0])*200.0, 3) if pair[1] else "", int(pair[1])))
            temporary_csv.replace(session / "speed.csv")
        from speed_ocr import correct_speed_sequence
        session_indices = {}
        for index, item in enumerate(frames):
            session_indices.setdefault(item[2].parent.parent, []).append(index)
        for indices in session_indices.values():
            corrected = correct_speed_sequence([float(speed_vectors[i][0])*200 if speed_vectors[i][1] else None for i in indices])
            for i, value in zip(indices, corrected):
                speed_vectors[i] = speed_features(value)
        found = sum(1 for pair in speed_vectors if pair[1])
        announce("info", message=f"Speed OCR: {found}/{len(speed_vectors)} frames readable")
    # Retain only class channels observed in the top-15 slots of any frame.
    # This is deliberately done after all frames have been detected.
    raw = np.asarray(feature_vectors, dtype=np.float32)
    full_count = len(classes)
    box_matrix = raw[:, :SLOTS * (full_count + 6)].reshape(-1, SLOTS, full_count + 6)
    active_ids = np.flatnonzero(np.any(box_matrix[:, :, :full_count] > 0, axis=(0, 1))).tolist()
    has_road = args.detector in ("yolopv2", "pidnet", "yolo26road", "yolo26roadft")
    compact = compact_features(raw, full_count, active_ids, road=has_road)
    detector_feature_count = compact.shape[1]
    if uses_speed:
        compact = np.concatenate((compact, np.asarray(speed_vectors, dtype=np.float32)), axis=1)
    announce("info", message=f"Retained {len(active_ids)} of {full_count} detected classes")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": SCHEMA, "target_alignment": "next_frame", "slots": SLOTS, "classes": classes,
        "active_class_ids": active_ids,
        "active_classes": [classes[i] for i in active_ids],
        "road_features": ROAD_FEATURES if has_road else 0,
        **({"road_sample_heights": list(ROAD_SAMPLE_HEIGHTS)} if has_road else {}),
        "keys": keys,
        "detector": args.detector, "weights": args.weights,
        **({"semantic_sha256": bundled_semantic_hash()} if args.detector == "yolo26roadft" else {}),
        **({"pidnet_pipeline": 1, "yolo_imgsz": 256} if args.detector == "pidnet" else {}),
        "confidence": args.confidence,
        "feature_count": compact.shape[1],
        "detector_feature_count": detector_feature_count,
        "speed_features": SPEED_FEATURES if uses_speed else 0,
        "frames": len(frames), "signature": signature,
    }
    # Write atomically: a cancelled preprocessing pass must not create a valid cache.
    temporary = cache_file.with_suffix(".partial.npz")
    np.savez_compressed(temporary, x=compact,
                        y=np.asarray(labels, dtype=np.float32),
                        groups=np.asarray(groups, dtype=str))
    temporary.replace(cache_file)
    meta_file.write_text(json.dumps(metadata, indent=2))
    announce("prepared", cache=str(cache_file), metadata=str(meta_file),
             features=metadata["feature_count"], frames=len(frames))
    return cache_file, metadata


def parse_keys(value):
    keys = [int(x.strip()) for x in value.split(",")]
    if len(keys) not in (4,5) or len(set(keys)) != len(keys) or not all(0 <= k < 256 for k in keys):
        raise ValueError("Specify four or five distinct macOS keycodes: accelerate, brake, left, right, optional handbrake.")
    if len(keys) == 4 and 49 not in keys:
        keys.append(49)
    return keys


def build_mlp(feature_count: int, hidden: list[int], dropout: float, outputs=4):
    import torch.nn as nn
    layers = []
    previous = feature_count
    for units in hidden:
        layers += [nn.Linear(previous, units), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous = units
    layers.append(nn.Linear(previous, outputs))
    return nn.Sequential(*layers)


from epochsignal import add_monitor_arguments, monitored_classifier, report_classifier_epoch
import time

def mirror_training_batch(x, y, metadata, left, right, selected):
    """Mirror only selected training rows; never mutate the preprocessing cache."""
    if not selected.any():
        return x, y
    x = x.clone()
    y = y.clone()
    n = len(metadata["active_classes"])
    size = metadata["slots"] * (n + 6)
    boxes = x[selected, :size].reshape(-1, metadata["slots"], n + 6)
    boxes[..., n] = torch_where_valid(boxes[..., n], boxes[..., n+5])
    x[selected, :size] = boxes.reshape(-1, size)
    road = metadata.get("road_features", 0)
    if road:
        spans = x[selected, size:size+road].reshape(-1, road//3, 3)
        left_edge, right_edge = spans[...,0].clone(), spans[...,1].clone()
        import torch
        valid = spans[...,2] > 0
        spans[...,0] = torch.where(valid, 1-right_edge, left_edge)
        spans[...,1] = torch.where(valid, 1-left_edge, right_edge)
        x[selected,size:size+road] = spans.reshape(-1,road)
    y[selected,left], y[selected,right] = y[selected,right].clone(), y[selected,left].clone()
    return x,y


def torch_where_valid(x, valid):
    import torch
    return torch.where(valid > 0, 1-x, x)


@monitored_classifier
def train(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    cache_file, metadata = prepare(args)
    with np.load(cache_file, allow_pickle=False) as data:
        x = data["x"].copy()
        y = data["y"].copy()
        groups = data["groups"].copy()
    if x.shape != (len(y), metadata["feature_count"]) or y.shape[1] != len(metadata["keys"]):
        raise ValueError("Preprocessed dataset has invalid dimensions.")
    # Chronological 90/10 split *within each session*: no random frame leakage.
    train_idx, val_idx = [], []
    explicit = any((Path(args.dataset) / n).is_dir() for n in ("val", "validation"))
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if explicit:
            (val_idx if Path(group).parts[:1] in [("val",), ("validation",)] else train_idx).extend(indices.tolist())
            continue
        if len(indices) < 4:
            train_idx.extend(indices.tolist())
            continue
        cut = max(1, min(len(indices) - 1, int(len(indices) * .9)))
        train_idx.extend(indices[:cut].tolist())
        val_idx.extend(indices[cut:].tolist())
    key_count = len(metadata["keys"])
    flip_pair = None
    if args.horizontal_flip > 0:
        keys = metadata["keys"]
        if args.flip_left is None or args.flip_right is None or args.flip_left == args.flip_right or args.flip_left not in keys or args.flip_right not in keys:
            raise ValueError("Horizontal flip requires distinct left and right key codes included in the model.")
        flip_pair = (keys.index(args.flip_left), keys.index(args.flip_right))
    single = args.single_action
    offset = int(single and not args.force_key)
    if args.force_key and not single:
        raise ValueError("--force-key requires --single-action")
    if single:
        frames = recording_data(Path(args.dataset), metadata["keys"])
        if len(frames) != len(y):
            raise ValueError("Cached frame count mismatch; rebuild preprocessing with --force")
        keep = np.ones(len(y), dtype=bool)
        last_group = None
        for i,(group,t,path,target) in enumerate(frames):
            if group != last_group:
                events = sorted((float(e["t"]), j, int(float(e["keycode"]))) for j,e in enumerate(rows(path.parent / "events.csv")) if e.get("type") == "key_down" and float(e.get("autorepeat") or 0)==0)
                cursor = 0
                recent = {}
                last_group = group
            while cursor < len(events) and events[cursor][0] <= t:
                stamp, order, key = events[cursor]
                recent[key] = (stamp, order)
                cursor += 1
            active = np.flatnonzero(y[i])
            if len(active)>1:
                if any(metadata["keys"][k] not in recent for k in active):
                    keep[i] = False
                    continue
                winner = max(active, key=lambda k:recent[metadata["keys"][k]])
                y[i] = 0
                y[i,winner] = 1
            elif not len(active) and args.force_key:
                keep[i] = False
        train_idx = [i for i in train_idx if keep[i]]
        val_idx = [i for i in val_idx if keep[i]]
        announce("info", message=f"Exclusive filtering retained {len(train_idx)} training and {len(val_idx)} validation frames")
    if not train_idx or not val_idx:
        raise ValueError("Need at least one recording of four or more frames for validation.")
    for name, indices in (("Training", train_idx), ("Validation", val_idx)):
        labels = y[indices]
        idle = int((~labels.astype(bool).any(axis=1)).sum())
        announce("info", message=f"{name}: {len(indices)} frames; idle {idle} ({100*idle/len(indices):.1f}%); key counts {dict(zip(metadata['keys'], labels.sum(axis=0).astype(int).tolist()))}")
    hidden = [int(v) for v in args.hidden.split(",") if v.strip()]
    if not (1 <= len(hidden) <= 6 and all(1 <= n <= 2048 for n in hidden)):
        raise ValueError("Provide 1 to 6 hidden layer sizes, each 1..2048.")
    if not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be in [0,1).")
    torch.manual_seed(7)
    device = torch.device(choose_device())
    model = build_mlp(metadata["feature_count"], hidden, args.dropout, key_count+offset).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss() if single else nn.BCEWithLogitsLoss()
    def target(y):
        return (torch.where(y.any(dim=1), y.argmax(dim=1)+1, 0) if offset else y.argmax(dim=1)) if single else y
    thresholds = [0.5]*key_count
    def decode(logits):
        return torch.nn.functional.one_hot(logits.argmax(dim=1), key_count+offset)[:,offset:].bool() if single else logits.sigmoid() >= logits.new_tensor(thresholds)
    val_x = torch.from_numpy(x[val_idx]).to(device)
    val_y = torch.from_numpy(y[val_idx]).to(device)
    directory = Path(args.output) / "mlp"
    directory.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    start_epoch = 0
    checkpoint = directory / "latest.pt" if args.resume else Path(args.init_checkpoint) if args.init_checkpoint else None
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("mode") != "mlp" or saved.get("features") != metadata or saved.get("hidden") != hidden or saved.get("dropout") != args.dropout or saved.get("single_action", False) != single or (single and saved.get("include_none", True) != bool(offset)):
            raise ValueError("Checkpoint configuration does not match this training run")
        model.load_state_dict(saved["model"])
        thresholds = saved.get("key_thresholds", thresholds)
        if args.resume:
            if "optimizer" not in saved or "epoch" not in saved:
                raise ValueError("Checkpoint has no optimizer/epoch state; use initialization instead")
            optimizer.load_state_dict(saved["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
            start_epoch = saved["epoch"]
            best = saved.get("best_loss", float("inf"))
    end_epoch = start_epoch + args.epochs
    args.reported_epoch = start_epoch
    if args.monitor is not None:
        args.monitor.target_epochs = end_epoch
        args.monitor.update(start_epoch, {}, status="running")

    preview_frames = recording_data(Path(args.dataset).expanduser(), metadata["keys"])
    target_times = {}
    for session in sessions_under(Path(args.dataset).expanduser()):
        chronological = sorted(rows(session / 'frames.csv'), key=lambda row: float(row['t']))
        for current, following in zip(chronological, chronological[1:]):
            target_times[session / current['file']] = float(following['t'])
    preview_samples = [(phase, int(i), preview_frames[int(i)][2]) for phase, indices in (("Training",train_idx),("Validation",val_idx)) for i in np.asarray(indices)[np.linspace(0,len(indices)-1,min(3,len(indices)),dtype=int)]]
    for epoch in range(start_epoch+1,end_epoch+1):
        epoch_started = time.perf_counter()
        epoch_indices, used, cap = balanced_mlp_indices(train_idx,y,42+epoch)
        announce("info",message=f"Balanced epoch {epoch}: {len(epoch_indices)}/{len(train_idx)} frames; key counts {used[:-1].tolist()}, idle {used[-1]}, cap {cap}")
        epoch_x, epoch_y = torch.from_numpy(x[epoch_indices]), torch.from_numpy(y[epoch_indices])
        if flip_pair is not None:
            selected = torch.rand(len(epoch_x)) < args.horizontal_flip
            epoch_x, epoch_y = mirror_training_batch(epoch_x, epoch_y, metadata, *flip_pair, selected)
        loader = DataLoader(TensorDataset(epoch_x,epoch_y),batch_size=args.batch,shuffle=True)
        model.train()
        losses = []
        recorded = torch.zeros(key_count)
        predicted = torch.zeros(key_count)
        count = 0
        probability_error = 0.0
        for step, (batch_x, batch_y) in enumerate(loader,1):
            predictions = model(batch_x.to(device))
            loss = criterion(predictions, target(batch_y.to(device)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            recorded += batch_y.detach().sum(0).cpu()
            predicted += decode(predictions.detach()).sum(0).cpu()
            probabilities = predictions.detach().softmax(dim=1)[:,offset:] if single else predictions.detach().sigmoid()
            probability_error += float((probabilities-batch_y.to(device)).abs().sum())
            count += len(batch_y)
            if step == 1 or step % 10 == 0 or step == len(loader):
                announce("batch",epoch=epoch,phase="train",completed=step,total=len(loader))
        model.eval()
        announce("batch",epoch=epoch,phase="val",completed=0,total=1)
        with torch.no_grad():
            val_logits = model(val_x)
            validation = criterion(val_logits, target(val_y)).item()
            if not single:
                thresholds = calibrate_key_thresholds(val_logits.sigmoid().cpu().numpy(),val_y.cpu().numpy())
                announce("info",message="Calibrated key thresholds: "+", ".join(f"{k}: {v:.4f}" for k,v in zip(metadata["keys"],thresholds)))
                # Recompute training distribution using the same final model and thresholds.
                predicted = torch.zeros(key_count)
                for start in range(0,len(epoch_indices),args.batch):
                    tx=epoch_x[start:start+args.batch].to(device)
                    predicted += decode(model(tx)).sum(0).cpu()
            accuracy = (decode(val_logits) == val_y.bool()).all(dim=1).float().mean().item()
            from common_metrics import record_metrics
            val_probabilities = val_logits.softmax(dim=1)[:,offset:] if single else val_logits.sigmoid()
            from common_metrics import temporal_keyboard_accuracy
            validation_rows = [preview_frames[int(index)] for index in val_idx]
            temporal_accuracy = temporal_keyboard_accuracy(
                (decode(val_logits) if single else val_probabilities >= .5).cpu().numpy(),
                val_y.cpu().numpy(), [target_times[row[2]] for row in validation_rows], [row[0] for row in validation_rows])
            record_metrics(directory, epoch, 'train', announce, keyboard_mae=probability_error/(count*key_count))
            record_metrics(directory, epoch, 'validation', announce, keyboard_mae=float((val_probabilities-val_y).abs().mean()), temporal_keyboard_accuracy=temporal_accuracy)
            announce("distribution", keys=metadata["keys"], series={
                "train_recorded": (recorded*100/count).tolist(),
                "train_predicted": (predicted*100/count).tolist(),
                "validation_recorded": (val_y.float().mean(0)*100).cpu().tolist(),
                "validation_predicted": (decode(val_logits).float().mean(0)*100).cpu().tolist()})
        state = {
            "mode": "mlp", "schema": SCHEMA, "model": model.state_dict(), "single_action": single, "include_none": bool(offset),
            "features": metadata, "hidden": hidden, "dropout": args.dropout,
            "epoch": epoch, "validation_loss": validation, "key_thresholds": thresholds if not single else None,
        }
        state.update(optimizer=optimizer.state_dict(), epoch=epoch, best_loss=min(best, validation))
        temporary = directory / "latest.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(directory / "latest.pt")
        if validation < best:
            best = validation
            torch.save(state, directory / "best.pt")
        with (directory / "metrics.csv").open("a" if epoch > 1 else "w") as out:
            writer = csv.writer(out)
            if epoch == 1:
                writer.writerow(("epoch", "train_loss", "val_loss", "val_accuracy"))
            writer.writerow((epoch, sum(losses) / len(losses), validation, accuracy))
        preview = None
        try:
            preview = epoch_prediction_preview(directory, epoch, preview_samples, model, x, y, metadata, device, decode)
            announce("prediction_preview", path=str(preview.resolve()))
        except Exception as exc:
            announce("info", message=f"Prediction preview failed: {exc}")
        report_classifier_epoch(args, directory, epoch, sum(losses)/len(losses), validation, accuracy, time.perf_counter()-epoch_started, preview=preview)
        announce("epoch", epoch=epoch, total=end_epoch,
                 train_loss=sum(losses) / len(losses),
                 val_loss=validation, accuracy=accuracy)
    announce("done", message=f"MLP trained. Checkpoints: {directory}/best.pt and latest.pt")


def worker(checkpoint, threshold=0.5, exclusive=False, force_key=False, speed_limit=50.0, recovery_wait=15.0, recovery_pulse=0.5):
    """JSON-lines inference worker compatible with macOS PlayController.

    Inputs include an image path; outputs key actions. YOLO is frozen at runtime.
    """
    import torch
    from PIL import Image
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("mode") != "mlp" or state.get("schema") != SCHEMA:
        raise ValueError("Not a compatible MLP checkpoint.")
    metadata = state["features"]
    if metadata.get("road_features") and metadata.get("road_sample_heights") != list(ROAD_SAMPLE_HEIGHTS):
        raise ValueError("Road sampling changed; rebuild YOLO features and train a new checkpoint.")
    if metadata["detector"] == "pidnet" and metadata.get("pidnet_pipeline") != 1:
        raise ValueError("PIDNet inference resolution changed; rebuild features and retrain.")
    key_count = len(metadata["keys"])
    single = state.get("single_action", False)
    offset = int(single and state.get("include_none", True))
    model = build_mlp(metadata["feature_count"], state["hidden"], state["dropout"], key_count+offset)
    model.load_state_dict(state["model"])
    device = choose_device()
    model.to(device).eval()
    if metadata["detector"] == "yolo26roadft" and metadata.get("semantic_sha256") != bundled_semantic_hash():
        raise ValueError("Bundled semantic weights changed since preprocessing; retrain the MLP.")
    detector, classes = load_detector(metadata["detector"], metadata["weights"])
    if classes != metadata["classes"]:
        raise ValueError("YOLO class vocabulary changed since preprocessing.")
    calibrated=state.get("key_thresholds")
    key_thresholds=np.asarray(calibrated if calibrated is not None else [threshold]*key_count,dtype=np.float32)
    held = set()
    announce("ready", mouse_mode="disabled", message="MLP + frozen YOLO ready", keys=[int(k) for k in metadata["keys"]])
    from speed_ocr import load_region, read_speed, speed_features
    region_cache = {}
    from concurrent.futures import ThreadPoolExecutor
    ocr_pool = ThreadPoolExecutor(max_workers=1)
    stationary_since = None
    pulse_until = 0.0
    last_reading = None
    from speed_ocr import TemporalSpeedFilter
    speed_filter = TemporalSpeedFilter()
    filter_session = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("kind") == "reset":
                speed_filter = TemporalSpeedFilter()
                filter_session = None
                stationary_since = last_reading = None
                pulse_until = 0.0
                announce("reset")
                continue
            with Image.open(request["image"]) as image:
                frame = np.array(image.convert("RGB"))
            speed_future = None
            speed_status = "OCR disabled"
            if metadata.get("speed_features", 0) or request.get("speed_session") or speed_limit > 0 or recovery_wait > 0:
                session = request.get("speed_session", "")
                if session not in region_cache:
                    try:
                        region_cache[session] = load_region(Path(session)) if session else None
                    except Exception as error:
                        print(f"Speed OCR configuration failed: {error}", file=sys.stderr, flush=True)
                        region_cache[session] = None
                if region_cache[session] is not None:
                    speed_future = ocr_pool.submit(read_speed, frame, region_cache[session])
                    speed_status = "OCR unreadable"
                else:
                    speed_status = "No speedometer region configured"
            features = predict_features(detector, frame, len(classes),
                                        metadata["confidence"], device)
            features = compact_features(
                features, len(classes), metadata["active_class_ids"],
                road=bool(metadata["road_features"])
            )
            try:
                speed = speed_future.result() if speed_future is not None else None
            except Exception as error:
                print(f"Speed OCR failed: {error}", file=sys.stderr, flush=True)
                speed = None
                speed_status = "OCR failed"
            current_session = request.get("speed_session")
            if current_session != filter_session:
                speed_filter = TemporalSpeedFilter()
                filter_session = current_session
            raw_speed = speed
            speed = speed_filter.update(speed) if current_session else None
            if metadata.get("speed_features", 0):
                features = np.concatenate((features, speed_features(speed)))
            with torch.no_grad():
                tensor = torch.from_numpy(features).unsqueeze(0).to(device)
                logits = model(tensor)[0]
                probs = (logits.softmax(0)[offset:] if single else logits.sigmoid()).cpu().numpy()
                states = np.arange(key_count)+offset == int(logits.argmax()) if single else probs >= key_thresholds
                if exclusive and (force_key or not single):
                    winner = int(probs.argmax())
                    states = np.arange(len(probs)) == winner if force_key or probs[winner]>=key_thresholds[winner] else np.zeros(len(probs), dtype=bool)
                for a, b in ((0, 1), (2, 3)):
                    if states[a] and states[b]:
                        states[b if probs[a] >= probs[b] else a] = False
            now = time.monotonic()
            valid_speed = speed is not None and np.isfinite(speed) and speed >= 0
            if not valid_speed or (last_reading is not None and now-last_reading > 2.0):
                stationary_since = None
                pulse_until = 0.0
            last_reading = now if valid_speed else None
            if valid_speed and speed <= 0.5 and recovery_wait > 0 and recovery_pulse > 0:
                if stationary_since is None:
                    stationary_since = now
                if now >= pulse_until and now-stationary_since >= recovery_wait:
                    pulse_until = now + recovery_pulse
                    stationary_since = pulse_until
            else:
                stationary_since = None
            if valid_speed and now < pulse_until:
                states[0] = True
                states[1] = False
                if key_count > 4:
                    states[4] = False
            limiter_active = bool(valid_speed and speed_limit > 0 and speed > speed_limit)
            if limiter_active:
                states[0] = False
                pulse_until = 0.0
            if valid_speed:
                speed_status = "Limiter active: acceleration blocked" if limiter_active else ("Recovery pulse active" if now < pulse_until else "OCR valid")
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
            actions.sort(key=lambda action: action["down"])
            announce("prediction", actions=actions, speed_kmh=speed, speed_status=speed_status, key_probabilities={str(k):float(p) for k,p in zip(metadata["keys"],probs)}, key_thresholds={str(k):float(t) for k,t in zip(metadata["keys"],key_thresholds)} if not single else None, desired_keys=[int(k) for k,down in zip(metadata["keys"],states) if down])
        except Exception as error:
            announce("error", message=str(error))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "train", "worker"])
    p.add_argument("--dataset", default="")
    p.add_argument("--output", default="")
    p.add_argument("--detector", default="yolo26roadft", choices=[*PRESETS, "yolopv2", "pidnet", "yolo26road", "yolo26roadft", "custom"])
    p.add_argument("--weights", default="", help="Custom Ultralytics .pt weights")
    p.add_argument("--confidence", type=float, default=.25)
    p.add_argument("--keys", default="126,125,123,124,49",
                   help="macOS keycodes for accelerate,brake,left,right")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--hidden", default="256,128")
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--mlx-export", default="", help="Export prepared features for native Swift training")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--detect-batch", type=int, default=128)
    p.add_argument('--single-action', action='store_true')
    p.add_argument('--force-key', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--init-checkpoint', default='')
    p.add_argument("--horizontal-flip", type=float, default=0)
    p.add_argument("--flip-left", type=int)
    p.add_argument("--flip-right", type=int)
    add_monitor_arguments(p)
    args = p.parse_args()
    if not 0 <= args.horizontal_flip <= 1:
        p.error("Horizontal flip probability must be between 0 and 1")
    if not 1 <= args.workers <= 64 or not 1 <= args.detect_batch <= 512:
        p.error("Workers must be between 1 and 64; detection batch between 1 and 512")
    if args.command == "worker":
        if not args.checkpoint:
            p.error("--checkpoint is required")
    elif not args.dataset or not args.output:
        p.error("--dataset and --output are required")
    if not 0 < args.confidence < 1 or args.epochs < 1 or args.batch < 1 or args.lr <= 0:
        p.error("Invalid confidence, epochs, batch size or learning rate")
    try:
        if args.command == "prepare":
            cache, metadata = prepare(args)
            if args.mlx_export:
                from export_mlx_mlp import export
                destination = Path(args.mlx_export)
                export(cache, cache.with_suffix(".json"), Path(args.dataset).expanduser(), destination)
                announce("mlx_prepared", path=str(destination))
        elif args.command == "train":
            train(args)
        else:
            worker(args.checkpoint)
    except Exception as error:
        announce("error", message=f"{type(error).__name__}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    cli()
