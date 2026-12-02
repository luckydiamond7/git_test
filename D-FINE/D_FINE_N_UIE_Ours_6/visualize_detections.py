"""Visualize SAMRegionEnhanceNet + N_5 D-FINE detections on enhanced images."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from D_FINE_N_UIE_Ours_6.components import (  # noqa: E402
    JointUIEDetector,
    build_sam_uie_from_checkpoint,
)
from src.core import YAMLConfig  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DUO_CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
COLORS = [
    (255, 64, 64),
    (64, 220, 96),
    (64, 160, 255),
    (255, 190, 48),
    (210, 80, 255),
    (64, 230, 220),
]


def image_paths(path):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {path}")
    paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"No supported images found in: {path}")
    return paths


def checkpoint_model_state(checkpoint):
    if "ema" in checkpoint and isinstance(checkpoint["ema"], dict):
        state = checkpoint["ema"].get("module")
        if state is not None:
            return state, "ema.module"
    if "model" in checkpoint:
        return checkpoint["model"], "model"
    return checkpoint, "checkpoint root"


def build_model(args, device):
    cfg = YAMLConfig(args.config)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    detector = cfg.model
    enhancer = build_sam_uie_from_checkpoint(args.uie_checkpoint)
    model = JointUIEDetector(enhancer, detector, preview_count=0)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    from D_FINE_N_UIE_Ours_6.joint_solver import N5JointSolver,JOINT_ARCHITECTURE
    if checkpoint.get('architecture')!=JOINT_ARCHITECTURE or checkpoint.get('detector_settings')!=N5JointSolver(cfg,None).detector_settings():
        raise ValueError('Use the matching Ours_6 joint checkpoint and config')
    state, state_name = checkpoint_model_state(checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()

    spatial_size = cfg.yaml_cfg.get("eval_spatial_size", [640, 640])
    height, width = int(spatial_size[0]), int(spatial_size[1])
    print(f"Loaded {state_name} from {args.checkpoint}")
    print(f"Inference size: {width}x{height}; device: {device}")
    return model, postprocessor, (height, width)


def class_name(label, names):
    label = int(label)
    return names[label] if 0 <= label < len(names) else f"class_{label}"


def draw_detections(image, labels, boxes, scores, threshold, names):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    line_width = max(2, round(min(image.size) / 320))

    for label, box, score in zip(labels.tolist(), boxes.tolist(), scores.tolist()):
        if score < threshold:
            continue
        x1, y1, x2, y2 = box
        x1 = max(0.0, min(float(image.width - 1), x1))
        y1 = max(0.0, min(float(image.height - 1), y1))
        x2 = max(0.0, min(float(image.width - 1), x2))
        y2 = max(0.0, min(float(image.height - 1), y2))
        color = COLORS[int(label) % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        text = f"{class_name(label, names)} {score:.2f}"
        text_box = draw.textbbox((x1, y1), text, font=font, stroke_width=1)
        text_h = text_box[3] - text_box[1] + 4
        text_y = max(0, y1 - text_h)
        text_w = text_box[2] - text_box[0] + 6
        draw.rectangle((x1, text_y, x1 + text_w, text_y + text_h), fill=color)
        draw.text((x1 + 3, text_y + 2), text, fill="black", font=font, stroke_width=0)
    return image


@torch.inference_mode()
def process_one(path, output_dir, model, postprocessor, transform, device, threshold, names, use_amp):
    from D_FINE_N_UIE_Ours_6.region_data import load_region_labels
    labels = load_region_labels(path)
    original = Image.open(path).convert("RGB")
    orig_w, orig_h = original.size
    samples = transform(original).unsqueeze(0).to(device)

    autocast_device = device.type if device.type in {"cuda", "cpu"} else "cpu"
    with torch.autocast(device_type=autocast_device, enabled=use_amp and device.type == "cuda"):
        sam_labels = torch.nn.functional.interpolate(labels[None, None].float().to(device), size=samples.shape[-2:], mode="nearest")[0].long()
        enhanced = model.enhance(samples, sam_labels).clamp(0.0, 1.0)
        outputs = model.detector(enhanced)
    target_sizes = torch.tensor([[orig_w, orig_h]], device=device)
    results = postprocessor(outputs, target_sizes)
    if isinstance(results, (list, tuple)) and results and isinstance(results[0], dict):
        result = results[0]
        labels, boxes, scores = result["labels"], result["boxes"], result["scores"]
    elif isinstance(results, dict):
        labels, boxes, scores = results["labels"], results["boxes"], results["scores"]
    else:
        labels, boxes, scores = results

    enhanced_pil = T.ToPILImage()(enhanced[0].float().cpu()).resize(
        (orig_w, orig_h), Image.Resampling.BILINEAR
    )
    result = draw_detections(
        enhanced_pil,
        labels[0].detach().cpu() if labels.ndim > 1 else labels.detach().cpu(),
        boxes[0].detach().cpu() if boxes.ndim > 2 else boxes.detach().cpu(),
        scores[0].detach().cpu() if scores.ndim > 1 else scores.detach().cpu(),
        threshold,
        names,
    )
    output_path = output_dir / path.name
    save_kwargs = {"quality": 95} if output_path.suffix.lower() in {".jpg", ".jpeg"} else {}
    result.save(output_path, **save_kwargs)
    sample_scores = scores[0] if scores.ndim > 1 else scores
    kept = int((sample_scores >= threshold).sum().item())
    print(f"{path.name} -> {output_path} ({kept} detections)")


def main(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = image_paths(args.input)
    names = args.class_names
    if names is None:
        names = DUO_CLASSES if "duo" in Path(args.config).name.lower() else []

    model, postprocessor, spatial_size = build_model(args, device)
    transform = T.Compose([T.Resize(spatial_size), T.ToTensor()])
    for path in paths:
        process_one(
            path, output_dir, model, postprocessor, transform, device,
            args.threshold, names, args.use_amp,
        )
    print(f"Done: {len(paths)} image(s) saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Save enhanced Ours detections with boxes, preserving input filenames."
    )
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--checkpoint", required=True)
    parser.add_argument("-i", "--input", required=True, help="Image file or a non-recursive image directory")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-d", "--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument(
        "--uie-checkpoint",
        default="/root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth",
    )
    parser.add_argument("--class-names", nargs="+", default=None)
    main(parser.parse_args())
