"""FGDPA inference with UIE_Net's optional paired PSNR/SSIM evaluation."""

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, resize, to_pil_image
from tqdm.auto import tqdm


UIE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = UIE_ROOT.parent
MODEL_ROOT = UIE_ROOT / "model"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from UIE_Net.dataset import find_images  # noqa: E402
from UIE_Net.losses import ssim  # noqa: E402
from uie import load_fgdpa_enhancer  # noqa: E402


def load_tensor(path, resize_size=0):
    with Image.open(path) as image:
        image = image.convert("RGB")
        original_size = image.size
        tensor = pil_to_tensor(image).float().div_(255.0)
    if resize_size > 0:
        tensor = resize(tensor, [resize_size, resize_size], antialias=True)
    return tensor, original_size


def psnr(prediction, target):
    mse = torch.mean((prediction - target) ** 2)
    if mse == 0:
        return torch.tensor(float("inf"), device=prediction.device)
    return 10.0 * torch.log10(1.0 / mse)


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    input_dir = Path(args.input_dir)
    target_dir = Path(args.target_dir) if args.target_dir else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(input_dir)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise RuntimeError(f"No supported images found in: {input_dir}")

    if target_dir is not None:
        missing = [path.name for path in image_paths if not (target_dir / path.name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} targets are missing; examples: {', '.join(missing[:5])}"
            )

    model = load_fgdpa_enhancer(
        args.checkpoint,
        device,
        channels=args.channels,
        rep_scale=args.rep_scale,
        fft_size=args.fft_size,
        model_type=args.model_type,
    )
    total_psnr = 0.0
    total_ssim = 0.0
    measured = 0
    processed = 0
    skipped = 0
    start_time = time.perf_counter()

    for input_path in tqdm(image_paths, desc="FGDPA UIE testing"):
        output_path = output_dir / input_path.name
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue

        input_tensor, original_size = load_tensor(input_path, args.resize)
        output = model(input_tensor.unsqueeze(0).to(device)).squeeze(0).clamp(0.0, 1.0)

        if target_dir is not None:
            target, _ = load_tensor(target_dir / input_path.name, args.resize)
            target = target.to(device)
            total_psnr += psnr(output, target).item()
            total_ssim += ssim(output.unsqueeze(0), target.unsqueeze(0)).item()
            measured += 1

        saved = output.cpu()
        if args.resize <= 0 and to_pil_image(saved).size != original_size:
            raise RuntimeError(f"Model changed the image size for {input_path.name}")
        to_pil_image(saved).save(output_path)
        processed += 1

    elapsed = time.perf_counter() - start_time
    print(f"Processed: {processed}, skipped: {skipped}")
    print(f"Output directory: {output_dir}")
    if processed:
        print(f"Total time: {elapsed:.3f} s, average: {elapsed / processed:.4f} s/image")
    if measured:
        print(f"Paired images: {measured}")
        print(f"Average PSNR: {total_psnr / measured:.4f} dB")
        print(f"Average SSIM: {total_ssim / measured:.6f}")


def parse_args():
    data_root = UIE_ROOT / "data" / "UJED"
    parser = argparse.ArgumentParser(
        description="FGDPA inference using UIE_Net test logic; provide --target-dir for paired metrics"
    )
    parser.add_argument("--input-dir", default=str(data_root / "test" / "input"))
    parser.add_argument("--target-dir", default=str(data_root / "test" / "target"))
    parser.add_argument("--output-dir", default=str(UIE_ROOT / "outputs" / "FGDPA_test"))
    parser.add_argument(
        "--checkpoint", default=str(UIE_ROOT / "snapshots_fgdpa" / "best_psnr.pth")
    )
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--rep-scale", type=int, default=4)
    parser.add_argument("--fft-size", type=int, default=32)
    parser.add_argument("--model-type", choices=["original", "slim"], default=None)
    parser.add_argument("--resize", type=int, default=256, help="0 keeps each original resolution")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
