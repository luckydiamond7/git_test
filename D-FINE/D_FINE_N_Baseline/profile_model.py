"""Profile the original D-FINE-N baseline with the PECGA calflops convention."""

import argparse
import copy
import sys
from pathlib import Path

import torch
from calflops import calculate_flops


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig  # noqa: E402


def checkpoint_model_state(path):
    """Return the detector state stored in a D-FINE checkpoint."""
    state = torch.load(path, map_location="cpu")
    model_state = state["ema"]["module"] if "ema" in state else state["model"]
    if any(key.startswith(("detector.", "enhancer.")) for key in model_state):
        raise ValueError("Use dfine_n_coco.pth, not a joint UIE-detector checkpoint")
    return model_state


def load_matching_weights(model, pretrained_state):
    """Load shape-compatible weights; task-specific heads may be skipped."""
    current_state = model.state_dict()
    matched = {
        key: value
        for key, value in pretrained_state.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    model.load_state_dict(matched, strict=False)
    return len(matched), len(pretrained_state) - len(matched)


def main():
    parser = argparse.ArgumentParser(
        description="Profile the original D-FINE-N baseline"
    )
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-t", "--tuning")
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = YAMLConfig(args.config)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    detector = cfg.model

    if args.tuning:
        matched, skipped = load_matching_weights(
            detector, checkpoint_model_state(args.tuning)
        )
        print(
            f"Loaded compatible COCO weights: matched={matched}, skipped={skipped}"
        )

    # Match src/misc/profiler_utils.py and the values printed in training logs:
    # profile a deployment-converted copy instead of the raw training graph.
    detector = copy.deepcopy(detector).to(args.device).deploy()
    shape = (args.batch_size, 3, args.height, args.width)
    flops, macs, tool_params = calculate_flops(
        model=detector,
        input_shape=shape,
        print_results=False,
        print_detailed=False,
        output_as_string=False,
    )

    params = sum(parameter.numel() for parameter in detector.parameters())
    print(f"Input shape: {shape}, device={args.device}")
    print(f"Deployed D-FINE-N: params={params:,} ({params / 1e6:.6f} M)")
    print(f"Deployed D-FINE-N: calflops_params={int(tool_params):,}")
    print(f"Deployed D-FINE-N: FLOPs={int(flops):,} ({flops / 1e9:.6f} G)")
    print(f"Deployed D-FINE-N: MACs={int(macs):,} ({macs / 1e9:.6f} G)")


if __name__ == "__main__":
    main()
