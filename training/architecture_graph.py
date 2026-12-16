#!/usr/bin/env python3
"""Trace the actual GameAINet forward graph and standalone AlexNet to SVG."""
import argparse
import importlib.util
import sys
from pathlib import Path
import torch
from torchvision.models import alexnet
from torchview import draw_graph

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--backbone", default="mobilenet")
    parser.add_argument("--simple-backbone", default="mobilenet")
    parser.add_argument("--hidden", default="256,128")
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--fusion", type=int, default=4096)
    parser.add_argument("--action", type=int, default=1024)
    parser.add_argument("--summary", type=int, default=1024)
    parser.add_argument("--simple-keys", type=int, default=5)
    parser.add_argument("--mlp-keys", default="126,125,123,124,49")
    args = parser.parse_args()
    if args.vocab_size < 2:
        parser.error("--vocab-size must be >= 2")
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "training"))
    spec = importlib.util.spec_from_file_location("gameainet_training", root / "training" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(args.backbone, vocab_size=args.vocab_size, horizon=30, fusion_width=args.fusion, action_width=args.action, summary_width=args.summary).to("meta").eval()
    v = args.vocab_size
    t = lambda *shape: torch.zeros(*shape, device="meta")
    inputs = (
        t(1,3,224,224), t(1,3,224,224), t(1,3,112,112),
        t(1,3,112,112), t(1,20,3,56,56), t(1,80),
        t(1,v), t(1,2), t(1,8192), [t(1,8192) for _ in range(3)]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    # No synthetic architecture: torchview observes executed operations.
    game = draw_graph(model, input_data=inputs,
                      device="meta", depth=4, expand_nested=True,
                      graph_name="Advanced_Vision", roll=True)
    game.visual_graph.render(filename="advanced", directory=str(args.output),
                             format="svg", cleanup=True)
    baseline = alexnet(weights=None).to("meta").eval()
    alex = draw_graph(baseline, input_size=(1,3,224,224),
                      device="meta", depth=4, expand_nested=True,
                      graph_name="AlexNet", roll=True)
    alex.visual_graph.render(filename="alexnet", directory=str(args.output),
                             format="svg", cleanup=True)
    from simple_vision import build
    from mlp_pipeline import build_mlp, parse_keys, SLOTS, ROAD_SAMPLES
    simple, _ = build(args.simple_backbone, args.simple_keys)
    simple = simple.to("meta").eval()
    draw_graph(simple, input_size=(1,3,224,224), device="meta", depth=4,
               expand_nested=True, graph_name="Simple_Vision", roll=True).visual_graph.render(
                   filename="simple", directory=str(args.output), format="svg", cleanup=True)
    # Representative full COCO feature vocabulary; actual dataset may filter classes.
    features = SLOTS * (80 + 6) + ROAD_SAMPLES * 3
    dense = build_mlp(features, [int(x) for x in args.hidden.split(",")],
                      args.dropout, len(parse_keys(args.mlp_keys))).to("meta").eval()
    draw_graph(dense, input_size=(1,features), device="meta", depth=4,
               expand_nested=True, graph_name="MLP_full_COCO_example", roll=True).visual_graph.render(
                   filename="mlp", directory=str(args.output), format="svg", cleanup=True)
    print("Created four architecture graphs; MLP uses representative full COCO input width.")

if __name__ == "__main__":
    main()
