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
    args = parser.parse_args()
    if args.vocab_size < 2:
        parser.error("--vocab-size must be >= 2")
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "training"))
    spec = importlib.util.spec_from_file_location("gameainet_training", root / "training" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model("resnet50", vocab_size=args.vocab_size, horizon=30).to("meta").eval()
    v = args.vocab_size
    t = lambda *shape: torch.zeros(*shape, device="meta")
    inputs = (
        t(1,3,224,224), t(1,3,224,224), t(1,3,112,112),
        t(1,3,112,112), t(1,20,3,56,56), t(1,80),
        t(1,v), t(1,2), t(1,8192), [t(1,8192) for _ in range(3)]
    )
    kwargs = {
        "control_available": t(1,1),
        "mouse_history": t(1,80),
        "previous_keyboard": t(1,30,v+5),
        "previous_mouse": t(1,30,4)
    }
    args.output.mkdir(parents=True, exist_ok=True)
    # No synthetic architecture: torchview observes executed operations.
    game = draw_graph(model, input_data=inputs, kwargs=kwargs,
                      device="meta", depth=4, expand_nested=True,
                      graph_name="GameAINet_ResNet50", roll=True)
    game.visual_graph.render(filename="gameainet", directory=str(args.output),
                             format="svg", cleanup=True)
    baseline = alexnet(weights=None).to("meta").eval()
    alex = draw_graph(baseline, input_size=(1,3,224,224),
                      device="meta", depth=4, expand_nested=True,
                      graph_name="AlexNet", roll=True)
    alex.visual_graph.render(filename="alexnet", directory=str(args.output),
                             format="svg", cleanup=True)
    print("Created gameainet.svg and alexnet.svg")

if __name__ == "__main__":
    main()
