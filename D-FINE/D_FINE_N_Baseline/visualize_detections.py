"""Save detection visualizations for Baseline, Ours_1, or Ours_2."""

import argparse
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VARIANT = Path(__file__).resolve().parent.name
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DUO_CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
COLORS = [(255, 64, 64), (64, 220, 96), (64, 160, 255), (255, 190, 48),
          (210, 80, 255), (64, 230, 220)]


def collect_images(input_path):
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input image/directory does not exist: {path}")
    images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise FileNotFoundError(f"No supported images found in: {path}")
    return images


def get_model_state(checkpoint):
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("ema"), dict):
        if checkpoint["ema"].get("module") is not None:
            return checkpoint["ema"]["module"], "ema.module"
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"], "model"
    return checkpoint, "checkpoint root"


def build_model(args, device):
    cfg = YAMLConfig(args.config)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    detector = cfg.model

    if VARIANT == "D_FINE_N_Baseline":
        model = detector
        enhanced_output = False
    elif VARIANT == "D_FINE_N_UIE_Ours_1":
        from D_FINE_N_UIE_Ours_1.detector_v6 import PECGAConfig, convert_detector_to_pecga
        convert_detector_to_pecga(
            detector, PECGAConfig(tuple(args.pecga_ranks), args.pecga_groups)
        )
        model = detector
        enhanced_output = False
    elif VARIANT == "D_FINE_N_UIE_Ours_2":
        from D_FINE_N_UIE_Ours_2.components import FrozenUIEDetector, build_frozen_lite_uie
        from D_FINE_N_UIE_Ours_2.detector_v6 import PECGAConfig, convert_detector_to_pecga
        convert_detector_to_pecga(
            detector, PECGAConfig(tuple(args.pecga_ranks), args.pecga_groups)
        )
        model = FrozenUIEDetector(build_frozen_lite_uie(args.uie_checkpoint), detector)
        enhanced_output = True
    else:
        raise RuntimeError(
            "Place this script in D_FINE_N_Baseline, D_FINE_N_UIE_Ours_1, "
            "or D_FINE_N_UIE_Ours_2"
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state, state_name = get_model_state(checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    size = cfg.yaml_cfg.get("eval_spatial_size", [640, 640])
    size = (int(size[0]), int(size[1]))
    print(f"Variant: {VARIANT}")
    print(f"Loaded {state_name} from {args.checkpoint}")
    print(f"Inference size: {size[1]}x{size[0]}; device: {device}")
    return model, postprocessor, size, enhanced_output


def unpack_result(results):
    if isinstance(results, (list, tuple)) and results and isinstance(results[0], dict):
        result = results[0]
        return result["labels"], result["boxes"], result["scores"]
    if isinstance(results, dict):
        return results["labels"], results["boxes"], results["scores"]
    return results


def first_sample(tensor, batched_dims):
    return tensor[0] if tensor.ndim == batched_dims else tensor


def draw_boxes(image, labels, boxes, scores, threshold, class_names):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width = max(2, round(min(image.size) / 320))
    for label, box, score in zip(labels.tolist(), boxes.tolist(), scores.tolist()):
        if score < threshold:
            continue
        label = int(label)
        x1, y1, x2, y2 = box
        x1 = max(0.0, min(image.width - 1.0, x1))
        y1 = max(0.0, min(image.height - 1.0, y1))
        x2 = max(0.0, min(image.width - 1.0, x2))
        y2 = max(0.0, min(image.height - 1.0, y2))
        color = COLORS[label % len(COLORS)]
        name = class_names[label] if 0 <= label < len(class_names) else f"class_{label}"
        text = f"{name} {score:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        text_box = draw.textbbox((x1, y1), text, font=font)
        text_w = text_box[2] - text_box[0] + 6
        text_h = text_box[3] - text_box[1] + 4
        text_y = max(0, y1 - text_h)
        draw.rectangle((x1, text_y, x1 + text_w, text_y + text_h), fill=color)
        draw.text((x1 + 3, text_y + 2), text, fill="black", font=font)
    return image


@torch.inference_mode()
def process_image(path, output_dir, model, postprocessor, transform, device,
                  threshold, class_names, use_amp, enhanced_output):
    original = Image.open(path).convert("RGB")
    orig_w, orig_h = original.size
    samples = transform(original).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
        if enhanced_output:
            enhanced = model.enhancer(samples).clamp(0.0, 1.0)
            outputs = model.detector(enhanced)
            canvas = T.ToPILImage()(enhanced[0].float().cpu()).resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            )
        else:
            outputs = model(samples)
            canvas = original.copy()

    target_sizes = torch.tensor([[orig_w, orig_h]], device=device)
    labels, boxes, scores = unpack_result(postprocessor(outputs, target_sizes))
    labels = first_sample(labels, 2).detach().cpu()
    boxes = first_sample(boxes, 3).detach().cpu()
    scores = first_sample(scores, 2).detach().cpu()
    result = draw_boxes(canvas, labels, boxes, scores, threshold, class_names)
    output_path = output_dir / path.name
    kwargs = {"quality": 95} if output_path.suffix.lower() in {".jpg", ".jpeg"} else {}
    result.save(output_path, **kwargs)
    count = int((scores >= threshold).sum().item())
    print(f"{path.name} -> {output_path} ({count} detections)")


def main(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    paths = collect_images(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = args.class_names
    if names is None:
        names = DUO_CLASSES if "duo" in Path(args.config).name.lower() else []
    model, postprocessor, size, enhanced_output = build_model(args, device)
    transform = T.Compose([T.Resize(size), T.ToTensor()])
    for path in paths:
        process_image(path, output_dir, model, postprocessor, transform, device,
                      args.threshold, names, args.use_amp, enhanced_output)
    print(f"Done: {len(paths)} image(s) saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=f"Save {VARIANT} detection visualizations with original filenames."
    )
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--checkpoint", required=True)
    parser.add_argument("-i", "--input", required=True, help="Image file or non-recursive image directory")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-d", "--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--pecga-ranks", type=int, nargs=4, default=[8, 20, 22, 48])
    parser.add_argument("--pecga-groups", type=int, default=2)
    parser.add_argument(
        "--uie-checkpoint",
        default="/root/sqwu/D-FINE/UIE_Net/snapshots/best_psnr.pth",
    )
    parser.add_argument("--class-names", nargs="+", default=None)
    main(parser.parse_args())
