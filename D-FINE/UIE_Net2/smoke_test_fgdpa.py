"""Fast structural checks for the FGDPA-to-UIE_Net migration."""

import argparse
import sys
from pathlib import Path

import torch


UIE_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = UIE_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from uie import FGDRAUIENet, load_fgdpa_enhancer  # noqa: E402


def main(args):
    device = torch.device(args.device)
    torch.manual_seed(0)
    model = FGDRAUIENet(
        channels=args.channels,
        rep_scale=args.rep_scale,
        fft_size=args.fft_size,
    ).to(device).eval()
    sample = torch.rand(1, 3, args.height, args.width, device=device)
    with torch.inference_mode():
        output = model(sample)
    assert output.shape == sample.shape, (output.shape, sample.shape)
    assert torch.isfinite(output).all(), "Original graph produced NaN/Inf"

    slim = model.slim().to(device).eval()
    with torch.inference_mode():
        slim_output = slim(sample)
    max_error = (output - slim_output).abs().max().item()
    if max_error > args.atol:
        raise AssertionError(
            f"Original/slim graph mismatch: max error {max_error:.8g} > {args.atol}"
        )
    print(
        f"Random forward passed: shape={tuple(output.shape)}, "
        f"original/slim max_error={max_error:.8g}"
    )

    for checkpoint in args.checkpoint:
        loaded = load_fgdpa_enhancer(
            checkpoint,
            device=device,
            channels=args.channels,
            rep_scale=args.rep_scale,
            fft_size=args.fft_size,
        )
        with torch.inference_mode():
            loaded_output = loaded(sample)
        assert loaded_output.shape == sample.shape
        assert torch.isfinite(loaded_output).all(), f"NaN/Inf from {checkpoint}"
        print(f"Checkpoint forward passed: {checkpoint}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--rep-scale", type=int, default=4)
    parser.add_argument("--fft-size", type=int, default=32)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
