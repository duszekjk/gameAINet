#!/usr/bin/env python3
"""Render exact saved project model architectures, plus historical AlexNet."""
import argparse
from pathlib import Path
import traceback
import torch
from torchvision.models import alexnet
from torchview import draw_graph
from graphviz import Digraph

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def render(name, model, **inputs):
        graph = draw_graph(model.eval(), device="meta", depth=4,
                           expand_nested=True, graph_name=name, roll=True, **inputs)
        graph.visual_graph.render(filename=name, directory=str(args.output),
                                  format="svg", cleanup=True)

    def saved(name):
        if not args.checkpoints:
            raise FileNotFoundError("Select a project checkpoint directory first.")
        path = Path(args.checkpoints) / name / "latest.pt"
        if not path.is_file():
            raise FileNotFoundError("No latest.pt checkpoint. Train this model first.")
        return torch.load(path, map_location="meta", weights_only=False)

    def mlp():
        from mlp_pipeline import build_mlp
        state = saved("mlp")
        meta = state["features"]
        offset = int(state.get("single_action", False) and state.get("include_none", True))
        model = build_mlp(meta["feature_count"], state["hidden"], state["dropout"],
                          len(meta["keys"]) + offset).to("meta")
        model.load_state_dict(state["model"], strict=True)
        render("mlp", model, input_size=(1, meta["feature_count"]))

    def simple():
        from simple_vision import build
        state = saved("simple")
        offset = int(state.get("single_action", False) and state.get("include_none", True))
        model, _ = build(state["backbone"], len(state["keys"]) + offset)
        model = model.to("meta")
        model.load_state_dict(state["model"], strict=True)
        render("simple", model, input_size=(1,3,224,224))

    def advanced():
        from train import Model
        state = saved("advanced")
        v = len(state["vocab"])
        widths = state.get("architecture_widths", {})
        model = Model(state["backbone"], v, pretrained=state.get("pretrained", False),
                      visual_projection=state.get("visual_projection", False),
                      unified_controls=state.get("unified_controls", False),
                      fusion_width=widths.get("fusion",4096),
                      action_width=widths.get("action",1024),
                      summary_width=widths.get("summary",1024)).to("meta")
        model.load_state_dict(state["model"], strict=True)
        model.future_enabled = state.get("future_frames", False)
        t = lambda *shape: torch.zeros(*shape, device="meta")
        render("advanced", model, input_data=(
            t(1,3,224,224), t(1,3,224,224), t(1,3,112,112),
            t(1,3,112,112), t(1,20,3,56,56), t(1,80),
            t(1,v), t(1,2), t(1,8192), [t(1,8192) for _ in range(3)]))

    for name, generate in [("mlp", mlp), ("simple", simple), ("advanced", advanced),
                           ("alexnet", lambda: render("alexnet", alexnet(weights=None).to("meta"), input_size=(1,3,224,224)))]:
        try:
            generate()
        except Exception as error:
            traceback.print_exc()
            graph = Digraph(name)
            graph.node("unavailable", str(error), shape="box")
            graph.render(filename=name, directory=str(args.output), format="svg", cleanup=True)

if __name__ == "__main__":
    main()
