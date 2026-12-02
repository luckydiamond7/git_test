"""Save one compact SAM region bundle per source image.

V2 preserves the original mask, JSON/RLE and RGB overlay outputs.
Only exact CPU algorithms, output safety and resumability are optimized.
"""

import argparse
import json
import os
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


def _mask_geometry(mask):
    mask = np.asarray(mask, dtype=bool)
    area = int(mask.sum())
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return mask, area, None
    cols = np.flatnonzero(mask.any(axis=0))
    return mask, area, (int(rows[0]), int(rows[-1])+1, int(cols[0]), int(cols[-1])+1)


def _geometry_iou(a, b):
    ma, area_a, ba = a
    mb, area_b, bb = b
    intersection = 0
    if ba is not None and bb is not None:
        y0, y1 = max(ba[0],bb[0]), min(ba[1],bb[1])
        x0, x1 = max(ba[2],bb[2]), min(ba[3],bb[3])
        if y0 < y1 and x0 < x1:
            intersection = int(np.logical_and(ma[y0:y1,x0:x1],mb[y0:y1,x0:x1]).sum())
    union = area_a + area_b - intersection
    return float(intersection) / max(float(union), 1.0)


def select_regions(regions, shape, max_regions, min_ratio, max_ratio, duplicate_iou):
    height, width = shape
    area = height * width
    candidates = [r for r in regions if min_ratio <= float(r["area"]) / max(area, 1) <= max_ratio]
    candidates.sort(key=lambda r: region_score(r, area), reverse=True)
    selected, geometries = [], []
    for region in candidates:
        geometry = _mask_geometry(region["segmentation"])
        if any(_geometry_iou(geometry, kept) >= duplicate_iou for kept in geometries):
            continue
        selected.append(region)
        geometries.append(geometry)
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
    """Identical uncompressed COCO-order RLE without a Python pixel loop."""
    pixels = mask.astype(np.uint8).reshape(-1, order="F")
    if not pixels.size:
        counts = [0]
    else:
        changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
        counts = np.diff(np.concatenate(([0], changes, [pixels.size]))).tolist()
        if pixels[0] != 0:
            counts.insert(0, 0)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def bbox_xywh(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])
    return [x0, y0, x1-x0+1, y1-y0+1]


def label_map_from_regions(regions, shape):
    labels = np.zeros(shape, dtype=np.uint16)
    for region_id, (mask, _) in enumerate(regions, start=1):
        labels[mask] = region_id
    return labels


def visualize(image_rgb, labels):
    overlay = image_rgb.copy()
    rng = np.random.default_rng(2026)
    colors = rng.integers(32, 256, size=(int(labels.max()) + 1, 3), dtype=np.uint8)
    foreground = labels > 0
    overlay[foreground] = (0.55 * overlay[foreground] + 0.45 * colors[labels[foreground]]).astype(np.uint8)
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    overlay[boundary & (labels > 0)] = 255
    return overlay


def output_paths(root, relative):
    png = relative.with_suffix(".png")
    return root / "masks" / png, root / "regions" / relative.with_suffix(".json"), root / "visualization" / png


def _save_png_atomic(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        image.save(temporary, format="PNG")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def existing_bundle(root, relative):
    mask_path, json_path, _ = output_paths(root, relative)
    if not all(p.is_file() and p.stat().st_size > 0 for p in (mask_path,json_path)):
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload['mask'] != str(mask_path.relative_to(root)):
            return None
        if payload['region_count'] != len(payload['regions']) or payload['region_count'] < 1:
            return None
        with Image.open(mask_path) as image:
            if image.size != (payload['width'], payload['height']):
                return None
        return payload
    except (OSError,ValueError,KeyError,TypeError):
        return None


def restore_visualization(source, relative, root, payload):
    mask_path, json_path, visual_path = output_paths(root, relative)
    with Image.open(source) as image:
        image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as image:
        labels = np.asarray(image, dtype=np.uint16)
    if labels.shape != image_rgb.shape[:2]:
        raise ValueError(f"Saved indexed mask and RGB dimensions disagree: {source}")
    _save_png_atomic(Image.fromarray(visualize(image_rgb, labels), mode="RGB"), visual_path)
    payload['visualization'] = str(visual_path.relative_to(root))
    _write_json_atomic(payload, json_path)


def save_bundle(source, relative, image_rgb, regions, root):
    mask_path, json_path, visual_path = output_paths(root, relative)
    for path in (mask_path, json_path, visual_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image_rgb.shape[:2]
    labels = label_map_from_regions(regions, (height, width))
    _save_png_atomic(Image.fromarray(labels, mode="I;16"), mask_path)
    _save_png_atomic(Image.fromarray(visualize(image_rgb, labels), mode="RGB"), visual_path)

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
    _write_json_atomic(payload, json_path)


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
    pending, repairs, skipped = [], [], 0
    for image_path in images:
        relative = image_path.relative_to(input_dir)
        payload = existing_bundle(output_dir, relative) if args.skip_existing else None
        if payload is not None:
            _, _, visual = output_paths(output_dir, relative)
            if visual.is_file() and visual.stat().st_size > 0 and payload.get('visualization') == str(visual.relative_to(output_dir)):
                skipped += 1
            else:
                repairs.append((image_path, relative, payload))
        else:
            pending.append(image_path)
    print(f"images_total: {len(images)}; complete_existing: {skipped}; visualization_repairs: {len(repairs)}; SAM_pending: {len(pending)}", flush=True)
    print(f"V2: mask + original RLE JSON + visualization; model={args.model_type}, device={args.device}; SAM settings unchanged", flush=True)
    repaired = 0
    for image_path, relative, payload in tqdm(repairs, desc="Restore visualization from existing masks"):
        try:
            restore_visualization(image_path, relative, output_dir, payload)
            repaired += 1
        except (OSError, ValueError) as error:
            print(f"Regenerating incomplete bundle {relative}: {error}", flush=True)
            pending.append(image_path)
    pending.sort()
    print(f"visualizations_restored: {repaired}; SAM_pending: {len(pending)}", flush=True)
    if not pending:
        print("All three-file bundles are complete; no SAM inference needed.", flush=True)
        return
    generator = build_generator(args)
    processed = total_regions = 0
    timings = dict(read=0., SAM=0., postprocess=0., save_with_visualization=0.)
    started = time.perf_counter()
    for image_path in tqdm(pending, desc="SAM V2 region bundles"):
        relative = image_path.relative_to(input_dir)
        tick = time.perf_counter()
        with Image.open(image_path) as image:
            image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        read_done = time.perf_counter()
        shape = image_rgb.shape[:2]
        generated = generator.generate(image_rgb)
        sam_done = time.perf_counter()
        selected = select_regions(generated, shape, args.max_regions, args.min_area_ratio, args.max_area_ratio, args.duplicate_iou)
        regions = make_disjoint_regions(selected, shape, args.min_region_pixels)
        if not regions:
            regions = [(np.ones(shape, dtype=bool), {"predicted_iou": 0.0, "stability_score": 0.0})]
        post_done = time.perf_counter()
        save_bundle(image_path, relative, image_rgb, regions, output_dir)
        save_done = time.perf_counter()
        current = dict(read=read_done-tick, SAM=sam_done-read_done,
                       postprocess=post_done-sam_done, save_with_visualization=save_done-post_done)
        for key in timings:
            timings[key] += current[key]
        processed += 1
        total_regions += len(regions)
        if processed == 1 or (args.timing_every > 0 and processed % args.timing_every == 0):
            print(f"\n[timing] image={relative} size={shape[1]}x{shape[0]} regions={len(regions)} "
                  + " ".join(f"{key}={value:.3f}s" for key,value in current.items()), flush=True)
        del generated, selected, regions, image_rgb
    print(f"images_total: {len(images)}")
    print(f"images_skipped_existing: {skipped}")
    print(f"visualizations_restored: {repaired}")
    print(f"images_processed: {processed}")
    print(f"regions: {total_regions}")
    print(f"output: {output_dir}")
    print(f"seconds: {time.perf_counter() - started:.2f}")
    print("stage_seconds: " + json.dumps(timings), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="V2: identical SAM mask, region JSON and visualization with exact CPU optimizations")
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
    parser.add_argument("--timing-every", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
