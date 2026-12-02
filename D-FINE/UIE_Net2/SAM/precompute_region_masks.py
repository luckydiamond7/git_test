"""Save one compact SAM region bundle per source image.

For every image this writes exactly three files: an indexed uint16 mask, one
JSON containing all disjoint regions as lossless RLE, and an RGB overlay.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

SAM_ROOT = Path(__file__).resolve().parent
SAM_REPO = SAM_ROOT / "segment-anything"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_CHECKPOINTS = {
    "vit_b": SAM_ROOT / "checkpoints" / "sam_vit_b_01ec64.pth",
    "vit_l": SAM_ROOT / "checkpoints" / "sam_vit_l_0b3195.pth",
    "vit_h": SAM_ROOT / "checkpoints" / "sam_vit_h_4b8939.pth",
}


def list_images(input_dir, recursive=False):
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in input_dir.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def mask_iou(a, b):
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection) / max(float(union), 1.0)


def region_score(region, image_area):
    ratio = float(region["area"]) / max(float(image_area), 1.0)
    return float(region["predicted_iou"]) * float(region["stability_score"]) * (0.5 + min(np.sqrt(max(ratio, 0.0)), 0.5))


def select_regions(regions, shape, max_regions, min_ratio, max_ratio, duplicate_iou):
    height, width = shape
    area = height * width
    candidates = [r for r in regions if min_ratio <= float(r["area"]) / max(area, 1) <= max_ratio]
    candidates.sort(key=lambda r: region_score(r, area), reverse=True)
    selected = []
    for region in candidates:
        mask = np.asarray(region["segmentation"], dtype=bool)
        if any(mask_iou(mask, kept["segmentation"]) >= duplicate_iou for kept in selected):
            continue
        selected.append(region)
        if max_regions > 0 and len(selected) >= max_regions:
            break
    return selected


def make_disjoint_regions(regions, shape, min_pixels):
    occupied = np.zeros(shape, dtype=bool)
    effective = []
    for region in sorted(regions, key=lambda r: int(r["area"])):
        mask = np.asarray(region["segmentation"], dtype=bool) & ~occupied
        if int(mask.sum()) < min_pixels:
            continue
        occupied |= mask
        effective.append((mask, region))
    effective.sort(key=lambda item: int(item[0].sum()), reverse=True)
    return effective


def encode_rle(mask):
    """Lossless uncompressed COCO-order RLE, directly JSON serializable."""
    pixels = mask.astype(np.uint8).reshape(-1, order="F")
    counts, previous, length = [], 0, 0
    for pixel in pixels:
        value = int(pixel)
        if value == previous:
            length += 1
        else:
            counts.append(length)
            previous, length = value, 1
    counts.append(length)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def bbox_xywh(mask):
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def label_map_from_regions(regions, shape):
    labels = np.zeros(shape, dtype=np.uint16)
    for region_id, (mask, _) in enumerate(regions, start=1):
        labels[mask] = region_id
    return labels


def visualize(image_rgb, labels):
    overlay = image_rgb.copy()
    rng = np.random.default_rng(2026)
    colors = rng.integers(32, 256, size=(int(labels.max()) + 1, 3), dtype=np.uint8)
    for region_id in range(1, int(labels.max()) + 1):
        mask = labels == region_id
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * colors[region_id]).astype(np.uint8)
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    overlay[boundary & (labels > 0)] = 255
    return overlay


def output_paths(root, relative):
    png = relative.with_suffix(".png")
    return root / "masks" / png, root / "regions" / relative.with_suffix(".json"), root / "visualization" / png


def save_bundle(source, relative, image_rgb, regions, root):
    mask_path, json_path, visual_path = output_paths(root, relative)
    for path in (mask_path, json_path, visual_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image_rgb.shape[:2]
    labels = label_map_from_regions(regions, (height, width))
    Image.fromarray(labels, mode="I;16").save(mask_path)
    Image.fromarray(visualize(image_rgb, labels), mode="RGB").save(visual_path)

    records = []
    for region_id, (mask, sam_region) in enumerate(regions, start=1):
        area = int(mask.sum())
        records.append({
            "id": region_id,
            "area": area,
            "area_ratio": area / float(height * width),
            "bbox_xywh": bbox_xywh(mask),
            "predicted_iou": float(sam_region.get("predicted_iou", 0.0)),
            "stability_score": float(sam_region.get("stability_score", 0.0)),
            "segmentation_rle": encode_rle(mask),
        })
    payload = {
        "source": str(source), "width": width, "height": height,
        "region_count": len(records),
        "mask": str(mask_path.relative_to(root)),
        "visualization": str(visual_path.relative_to(root)),
        "mask_format": "uint16 indexed PNG; 0=background, 1..N=region id",
        "overlap_rule": "small regions have priority; saved regions are disjoint",
        "regions": records,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))


def build_generator(args):
    if str(SAM_REPO) not in sys.path:
        sys.path.insert(0, str(SAM_REPO))
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    checkpoint = Path(args.sam_checkpoint) if args.sam_checkpoint else DEFAULT_CHECKPOINTS[args.model_type]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    model = sam_model_registry[args.model_type](checkpoint=str(checkpoint)).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return SamAutomaticMaskGenerator(
        model=model, points_per_side=args.points_per_side, points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh, stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area, output_mode="binary_mask",
    )


@torch.inference_mode()
def run(args):
    input_dir, output_dir = Path(args.input_dir).resolve(), Path(args.output_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    images = list_images(input_dir, args.recursive)
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        raise RuntimeError(f"No input images found in: {input_dir}")
    generator = build_generator(args)
    processed = total_regions = 0
    started = time.time()
    for image_path in tqdm(images, desc="SAM region bundles"):
        relative = image_path.relative_to(input_dir)
        if args.skip_existing and all(path.is_file() for path in output_paths(output_dir, relative)):
            continue
        with Image.open(image_path) as image:
            image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        shape = image_rgb.shape[:2]
        selected = select_regions(generator.generate(image_rgb), shape, args.max_regions, args.min_area_ratio, args.max_area_ratio, args.duplicate_iou)
        regions = make_disjoint_regions(selected, shape, args.min_region_pixels)
        if not regions:
            regions = [(np.ones(shape, dtype=bool), {"predicted_iou": 0.0, "stability_score": 0.0})]
        save_bundle(image_path, relative, image_rgb, regions, output_dir)
        processed += 1
        total_regions += len(regions)
    print(f"images_total: {len(images)}")
    print(f"images_processed: {processed}")
    print(f"regions: {total_regions}")
    print(f"output: {output_dir}")
    print(f"seconds: {time.time() - started:.2f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Save SAM mask + region JSON + visualization")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-type", choices=("vit_b", "vit_l", "vit_h"), default="vit_h")
    parser.add_argument("--sam-checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--points-per-batch", type=int, default=64)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--stability-score-thresh", type=float, default=0.92)
    parser.add_argument("--min-mask-region-area", type=int, default=100)
    parser.add_argument("--max-regions", type=int, default=32)
    parser.add_argument("--min-area-ratio", type=float, default=0.0005)
    parser.add_argument("--max-area-ratio", type=float, default=0.98)
    parser.add_argument("--duplicate-iou", type=float, default=0.92)
    parser.add_argument("--min-region-pixels", type=int, default=100)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
