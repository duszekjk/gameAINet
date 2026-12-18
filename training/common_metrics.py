"""Architecture-independent evaluation, separate from optimization losses."""
import csv
import numpy as np

def keyboard_mae(probabilities, targets):
    p, y = np.asarray(probabilities), np.asarray(targets)
    if p.shape != y.shape:
        raise ValueError("Keyboard probability and target shapes differ")
    return float(np.abs(p-y).mean()) if p.size else None

def temporal_keyboard_accuracy(predicted, targets, timestamps, sessions, tolerance=0.05):
    """Exact key-set match against any recorded state in the same session within tolerance."""
    p, y = np.asarray(predicted, dtype=bool), np.asarray(targets, dtype=bool)
    t, s = np.asarray(timestamps, dtype=float), np.asarray(sessions)
    if p.shape != y.shape or len(t)!=len(p) or len(s)!=len(p):
        raise ValueError("Mismatched evaluation rows")
    correct = 0
    for session in np.unique(s):
        indices = np.flatnonzero(s == session)
        indices = indices[np.argsort(t[indices], kind="stable")]
        times = t[indices]
        for i in indices:
            lo = np.searchsorted(times, t[i]-tolerance-1e-9, side="left")
            hi = np.searchsorted(times, t[i]+tolerance+1e-9, side="right")
            correct += int(np.any(np.all(y[indices[lo:hi]] == p[i], axis=1)))
    return correct/len(p) if len(p) else None

def mouse_mae(predicted, targets):
    return keyboard_mae(predicted, targets)

def record_metrics(directory, epoch, phase, emit, **metrics):
    path = directory / "common_metrics.csv"
    fields = ["epoch","phase","keyboard_mae","temporal_keyboard_accuracy","mouse_mae"]
    row = dict(epoch=epoch, phase=phase, **metrics)
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell()==0:
            writer.writeheader()
        writer.writerow(row)
    emit("common_metrics", **row)
