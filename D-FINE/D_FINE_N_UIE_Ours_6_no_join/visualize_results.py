"""Inference-only visualization for N5, Ours_6, and the no_join ablation."""

import argparse
import importlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VARIANT = Path(__file__).resolve().parent.name
SUPPORTED = {
    "D_FINE_N_UIE_Ours_N_5",
    "D_FINE_N_UIE_Ours_6",
    "D_FINE_N_UIE_Ours_6_no_join",
}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = [(255, 64, 64), (64, 220, 96), (64, 160, 255), (255, 190, 48),
          (210, 80, 255), (64, 230, 220)]


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() or path.exists() else PROJECT_ROOT / path


def collect_images(path, limit=0):
    if path.is_file() and path.suffix.lower() in SUFFIXES:
        paths = [path]
    elif path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    else:
        raise FileNotFoundError(f"Image file/directory does not exist: {path}")
    if not paths:
        raise FileNotFoundError(f"No supported images in {path}")
    return paths[:limit] if limit else paths


def checkpoint_state(checkpoint, choice="ema"):
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint must contain a state dictionary")
    ema = checkpoint.get("ema")
    if choice == "ema" and isinstance(ema, Mapping) and isinstance(ema.get("module"), Mapping):
        state, source = ema["module"], "ema.module"
    elif isinstance(checkpoint.get("model"), Mapping):
        state, source = checkpoint["model"], "model"
    elif isinstance(checkpoint.get("state_dict"), Mapping):
        state, source = checkpoint["state_dict"], "state_dict"
    else:
        state, source = checkpoint, "root"
    state = dict(state)
    for prefix in ("module.", "_orig_mod."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: value for k, value in state.items()}
    if not state or any(not hasattr(value, "shape") for value in state.values()):
        raise ValueError("No valid model weights found in checkpoint")
    return state, source


def infer_enhancer_width(state):
    weight = state.get("enhancer.stem.weight")
    if weight is None or len(weight.shape) != 4 or weight.shape[1] != 3:
        raise ValueError("A full enhancer+detector checkpoint is required, not a *_uie.pth export")
    if not any(key.startswith("detector.") for key in state):
        raise ValueError("Detector parameters are missing from checkpoint")
    return int(weight.shape[0])


def build_model(args, device, torch):
    if VARIANT not in SUPPORTED:
        raise RuntimeError(f"Place this script inside one of {sorted(SUPPORTED)}")
    sys.path.insert(0, str(PROJECT_ROOT))
    importlib.import_module(VARIANT)
    enhanced = VARIANT != "D_FINE_N_UIE_Ours_N_5"
    core = importlib.import_module(f"{VARIANT}.detector_n5.model" if enhanced else f"{VARIANT}.model")
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(resolve_path(args.config)))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    if args.size:
        cfg.yaml_cfg["eval_spatial_size"] = list(args.size)
    checkpoint = torch.load(resolve_path(args.checkpoint), map_location="cpu", weights_only=False)
    state, source = checkpoint_state(checkpoint, args.state)
    recorded_arch = checkpoint.get("detector_architecture" if enhanced else "architecture")
    if recorded_arch is not None and recorded_arch != core.ARCHITECTURE:
        raise ValueError("Checkpoint detector architecture does not match this version")
    detector = cfg.model
    if enhanced:
        enhancer_cls = importlib.import_module(f"{VARIANT}.sam_region_enhance_net").SAMRegionEnhanceNet
        # Identical parameter namespaces to the joint/independent training wrapper.
        model = torch.nn.Module()
        model.add_module("enhancer", enhancer_cls(width=infer_enhancer_width(state)))
        model.add_module("detector", detector)
    else:
        model = detector
    if args.size:
        # These two persistent buffers are geometry caches, not learned weights.
        current = model.state_dict()
        for key in list(state):
            if key.endswith(("decoder.anchors", "decoder.valid_mask")) and key in current:
                if state[key].shape != current[key].shape:
                    state[key] = current[key]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    size = tuple(int(v) for v in cfg.yaml_cfg.get("eval_spatial_size", [640, 640]))
    print(f"Version: {VARIANT}; weights: {source}; input HxW: {size}; device: {device}")
    del checkpoint, state
    return model, postprocessor, size, cfg.yaml_cfg, enhanced


def category_names(args, config):
    if args.class_names is not None:
        return dict(enumerate(args.class_names))
    ann = args.annotations
    if ann is None:
        ann = config.get("val_dataloader", {}).get("dataset", {}).get("ann_file")
    if ann is None:
        raise ValueError("Provide --annotations (COCO JSON) or --class-names")
    with resolve_path(ann).open(encoding="utf-8") as handle:
        categories = json.load(handle)["categories"]
    names = {int(item["id"]): str(item["name"]) for item in categories}
    if not config.get("remap_mscoco_category", False):
        expected = set(range(int(config["num_classes"])))
        if set(names) != expected:
            raise ValueError("Annotation category IDs must match the zero-based model class IDs")
    return names


def load_sam_labels(path, region_dir, expected_size, torch, np, Image):
    root = region_dir or path.parent.with_name(path.parent.name + "-regions")
    meta_path = root / "regions" / (path.stem + ".json")
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    with Image.open(root / meta["mask"]) as mask_image:
        array = np.asarray(mask_image, dtype=np.int64).copy()
    width, height = expected_size
    if array.shape != (height, width) or (meta["width"], meta["height"]) != (width, height):
        raise ValueError(f"Original image/SAM dimensions disagree: {path}")
    ids = np.unique(array)
    allowed = {0} | {int(item["id"]) for item in meta["regions"]}
    if not set(ids.tolist()).issubset(allowed) or not (ids > 0).any():
        raise ValueError(f"Invalid or empty SAM region map: {meta_path}")
    # IDs encode membership, not numerical semantic values; preserve background slot.
    _, inverse = np.unique(array, return_inverse=True)
    compact = inverse.reshape(array.shape) + int(not (array == 0).any())
    return torch.from_numpy(compact).long()


def unpack_result(results):
    if isinstance(results, (list, tuple)) and results and isinstance(results[0], Mapping):
        results = results[0]
    if isinstance(results, Mapping):
        values = results["labels"], results["boxes"], results["scores"]
    else:
        values = results
    return tuple(value[0] if value.ndim == dims else value
                 for value, dims in zip(values, (2, 3, 2)))


def get_font(ImageFont, image_size):
    size = max(14, round(min(image_size) / 40))
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_detections(canvas, labels, boxes, scores, names, threshold, ImageDraw, ImageFont):
    draw = ImageDraw.Draw(canvas)
    font = get_font(ImageFont, canvas.size)
    line_width = max(2, round(min(canvas.size) / 320))
    count = 0
    for label, box, score in zip(labels.tolist(), boxes.tolist(), scores.tolist()):
        if score < threshold or not all(math.isfinite(v) for v in [score, *box]):
            continue
        x1, y1, x2, y2 = box
        x1, x2 = [max(0., min(canvas.width - 1., v)) for v in (x1, x2)]
        y1, y2 = [max(0., min(canvas.height - 1., v)) for v in (y1, y2)]
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        text = f"{names.get(label, 'class_' + str(label))} {score:.2f}"
        color = COLORS[label % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        bounds = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        text_x = min(x1, max(0, canvas.width - text_w))
        text_y = max(0, y1 - text_h)
        draw.rectangle((text_x, text_y, text_x + text_w, text_y + text_h), fill=color)
        draw.text((text_x + 4 - bounds[0], text_y + 3 - bounds[1]),
                  text, fill="black", font=font)
        count += 1
    return count


def main(args):
    # Heavy imports are intentionally delayed: --help never loads models or touches CUDA.
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    paths = collect_images(resolve_path(args.input), args.limit)
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model, postprocessor, size, config, enhanced_model = build_model(args, device, torch)
    names = category_names(args, config)
    region_dir = resolve_path(args.sam_dir) if args.sam_dir else None
    canvas_kind = args.draw_on or ("enhanced" if enhanced_model else "original")
    if not enhanced_model and (canvas_kind == "enhanced" or args.save_enhanced):
        raise ValueError("The detector-only N5 model does not produce enhanced images")
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as source:
                original = source.convert("RGB")
            width, height = original.size
            array = np.asarray(original.resize((size[1], size[0]), Image.Resampling.BILINEAR),
                               dtype=np.float32).copy()
            sample = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device) / 255.
            if enhanced_model:
                regions = load_sam_labels(path, region_dir, original.size, torch, np, Image)
                regions = torch.nn.functional.interpolate(
                    regions[None, None].float(), size=size, mode="nearest")[:, 0].long().to(device)
                # Match the training/inference wrapper: SAM enhancement always uses FP32.
                with torch.autocast(device_type=device.type, enabled=False):
                    enhanced = model.enhancer(sample.float(), regions).clamp(0., 1.)
                detector_input = enhanced
            else:
                detector_input = sample
            with torch.autocast(device_type=device.type, enabled=args.use_amp and device.type == "cuda"):
                outputs = model.detector(detector_input) if enhanced_model else model(detector_input)
            # This repository's postprocessor expects [width, height].
            result = postprocessor(outputs, torch.tensor([[width, height]], device=device))
            labels, boxes, scores = [v.detach().cpu() for v in unpack_result(result)]
            if enhanced_model and (canvas_kind == "enhanced" or args.save_enhanced):
                rgb = enhanced[0].float().cpu().permute(1, 2, 0).numpy()
                enhanced_image = Image.fromarray((rgb * 255).round().clip(0, 255).astype(np.uint8))
                enhanced_image = enhanced_image.resize(original.size, Image.Resampling.BILINEAR)
                if args.save_enhanced:
                    folder = out / "enhanced_images"
                    folder.mkdir(exist_ok=True)
                    enhanced_image.save(folder / path.name)
            canvas = enhanced_image.copy() if canvas_kind == "enhanced" else original.copy()
            count = draw_detections(canvas, labels, boxes, scores, names, args.threshold, ImageDraw, ImageFont)
            destination = out / path.name
            canvas.save(destination, **({"quality": 95} if destination.suffix.lower() in {".jpg", ".jpeg"} else {}))
            print(f"{path.name} -> {destination} ({count} detections)")
    print(f"Saved {len(paths)} image(s) to {out}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--checkpoint", required=True, help="Full trained checkpoint; EMA is preferred")
    parser.add_argument("-i", "--input", required=True, help="Single image or flat image directory")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-d", "--device", default="cuda:0")
    parser.add_argument("--annotations", help="COCO JSON used to obtain class IDs and names")
    parser.add_argument("--sam-dir", help="SAM output root containing regions/ and masks/")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--draw-on", choices=["original", "enhanced"])
    parser.add_argument("--save-enhanced", action="store_true")
    parser.add_argument("--state", choices=["ema", "model"], default="ema")
    parser.add_argument("--class-names", nargs="+")
    parser.add_argument("--limit", type=int, default=0, help="0 processes every image")
    parser.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.limit < 0 or args.cpu_threads < 1:
        parser.error("threshold must be in [0,1]; limit >= 0; cpu-threads >= 1")
    if args.size and (min(args.size) < 128 or any(v % 32 for v in args.size)):
        parser.error("The three-scale 300-query decoder requires --size >= 128 and divisible by 32")
    return args


if __name__ == "__main__":
    main(parse_args())
