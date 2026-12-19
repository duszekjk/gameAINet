#!/usr/bin/env python3
"""One-time interchange export; no training or detector inference."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def export(cache, metadata, dataset, output):
    meta = json.loads(metadata.read_text())
    with np.load(cache, allow_pickle=False) as data:
        x = np.asarray(data["x"], dtype="<f4", order="C")
        y = np.asarray(data["y"], dtype="<f4", order="C")
        groups = data["groups"].tolist()
    keys = meta["keys"]
    if x.ndim != 2 or y.shape != (len(x), len(keys)) or x.shape[1] != meta["feature_count"] or len(groups) != len(x):
        raise ValueError("Cache dimensions do not match metadata")
    if not len(x) or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid cache values")
    if not all(isinstance(group, str) for group in groups):
        raise ValueError("Invalid recording groups")
    # Resolve exclusive targets using the same event ordering as the Python trainer.
    from mlp_pipeline import recording_data, rows
    frames = recording_data(dataset, keys)
    if len(frames) != len(y):
        raise ValueError("Cache frame count mismatch; rebuild preprocessing")
    exclusive = []
    last_group = None
    for i, (group, t, path, target) in enumerate(frames):
        if group != groups[i] or not np.array_equal(target, y[i]):
            raise ValueError("Cache frame order or labels changed; rebuild preprocessing")
        if group != last_group:
            events = sorted((float(e["t"]), j, int(float(e["keycode"])))
                            for j, e in enumerate(rows(dataset / group / "events.csv"))
                            if e.get("type") == "key_down" and float(e.get("autorepeat") or 0) == 0)
            cursor, recent, last_group = 0, {}, group
        while cursor < len(events) and events[cursor][0] <= t:
            stamp, order, key = events[cursor]
            recent[key] = (stamp, order)
            cursor += 1
        active = np.flatnonzero(y[i])
        if len(active) == 0:
            exclusive.append(0)
        elif len(active) == 1:
            exclusive.append(int(active[0]) + 1)
        elif any(keys[k] not in recent for k in active):
            exclusive.append(-1)
        else:
            exclusive.append(int(max(active, key=lambda k: recent[keys[k]])) + 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        x.tofile(stage / "features.f32")
        y.tofile(stage / "labels.f32")
        (stage / "manifest.json").write_text(json.dumps({
            "rows": len(x), "features": x.shape[1], "keys": keys,
            "groups": groups, "exclusiveTargets": exclusive,
            "explicitValidation": any((dataset / n).is_dir() for n in ("val", "validation")),
        }))
        (stage / "preprocessing.json").write_text(json.dumps(meta))
        os.rename(stage, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "metadata", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.cache, args.metadata, args.dataset, args.output)
