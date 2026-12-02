"""Fast structural checks for the LiteEnhanceNet-to-UIE_Net migration."""

import argparse
import sys
from pathlib import Path

import torch


UIE_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = UIE_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from lite_enhance_net import Mynet, load_lite_enhance_net  # noqa: E402


def main(args):
    device = torch.device(args.device)
    torch.manual_seed(0)
    model = Mynet(num_layers=args.num_layers).to(device).eval()
    sample = torch.rand(1, 3, args.height, args.width, device=device)
    with torch.inference_mode():
        output = model(sample)
    assert output.shape == sample.shape, (output.shape, sample.shape)
    assert torch.isfinite(output).all(), "LiteEnhanceNet produced NaN/Inf"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Random forward passed: shape={tuple(output.shape)}, parameters={parameters:,}")

    for checkpoint in args.checkpoint:
        loaded = load_lite_enhance_net(
            checkpoint,
            device=device,
            num_layers=args.num_layers,
        )
        with torch.inference_mode():
            loaded_output = loaded(sample)
        assert loaded_output.shape == sample.shape
        assert torch.isfinite(loaded_output).all(), f"NaN/Inf from {checkpoint}"
        print(f"Checkpoint forward passed: {checkpoint}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
