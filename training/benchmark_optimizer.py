#!/usr/bin/env python3
"""Isolated AdamW/MPS benchmark. Does not modify training checkpoints."""
import argparse
import gc
import json
import statistics
import time

import torch

GIB = 1024 ** 3


def memory():
    result = {}
    try:
        import psutil
        result["process_rss_gib"] = round(psutil.Process().memory_info().rss / GIB, 3)
    except ImportError:
        result["process_rss_gib"] = None
    if torch.backends.mps.is_available():
        for label, method in (("mps_tensor_gib", "current_allocated_memory"),
                              ("mps_driver_gib", "driver_allocated_memory")):
            fn = getattr(torch.mps, method, None)
            if fn:
                result[label] = round(fn() / GIB, 3)
    return result


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def make_shapes(checkpoint, max_elements):
    if checkpoint:
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = data.get("model", data.get("model_state_dict", data))
        if not isinstance(state, dict):
            raise ValueError("Checkpoint does not contain a model state dictionary")
        shapes = [tuple(t.shape) for t in state.values()
                  if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel()]
        print(json.dumps({"checkpoint_tensor_shapes": len(shapes),
                          "checkpoint_elements": sum(__import__("math").prod(x) for x in shapes)}), flush=True)
        return shapes
    # Representative mix of small and large trainable tensors, not the exact model.
    return [(1024, 1024)] * 8 + [(1024,)] * 64 + [(256, 256)] * 16


def run_variant(name, shapes, device, warmup, steps):
    params = []
    opt = None
    try:
        for shape in shapes:
            p = torch.nn.Parameter(torch.zeros(shape, device=device))
            p.grad = torch.ones_like(p)
            params.append(p)
        opts = {} if name == "default" else {name: True}
        opt = torch.optim.AdamW(params, lr=1e-4, **opts)
        sync(device)
        before = memory()
        times = []
        for i in range(warmup + steps):
            start = time.perf_counter()
            opt.step()
            sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        after = memory()
        return {"variant": name, "status": "ok",
                "median_ms": round(statistics.median(times), 3),
                "mean_ms": round(statistics.mean(times), 3),
                "p95_ms": round(sorted(times)[min(len(times)-1, __import__("math").ceil(.95*len(times))-1)], 3),
                "memory_before": before, "memory_after": after,
                "parameter_gib": round(sum(p.numel()*p.element_size() for p in params)/GIB, 3)}
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
        return {"variant": name, "status": "unsupported_or_failed", "error": str(error)}
    finally:
        del opt, params
        gc.collect()
        if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Optional latest.pt for realistic parameter shapes")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output", help="Optional JSON results file")
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("--warmup must be >=0 and --steps must be >=1")
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "torch": torch.__version__,
                      "memory_at_start": memory()}), flush=True)
    shapes = make_shapes(args.checkpoint, None)
    results = [run_variant(name, shapes, device, args.warmup, args.steps)
               for name in ("default", "foreach", "fused")]
    report = {"device": str(device), "torch": torch.__version__,
              "memory_at_end": memory(), "results": results}
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
