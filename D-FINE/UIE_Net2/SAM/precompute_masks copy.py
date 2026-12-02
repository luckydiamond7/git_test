"""Precompute lossless indexed SAM region maps for fast model training."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from sam_regions import DEFAULT_SAM_CHECKPOINT, DEFAULT_SAM_REPO, OnlineSAMRegionExtractor


SAM_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SAM_ROOT.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "RESIDE" / "test" / "input"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "RESIDE" / "test" / "mask"


def list_images(path, recursive=False):
    path = Path(path)
    pattern = "**/*" if recursive else "*"
    return sorted(
        item
        for item in path.glob(pattern)
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_to_tensor(image):
    array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)


def resolve_overlaps(masks, metadata, valid):
    """Create one label per pixel, allowing smaller regions to override larger."""

    masks = masks[valid].detach().float().cpu().numpy() > 0.5
    metadata = metadata[valid].detach().float().cpu().numpy()
    if not len(masks):
        height, width = masks.shape[-2:]
        return np.zeros((height, width), dtype=np.uint16), []

    areas = masks.reshape(len(masks), -1).sum(axis=1)
    order = np.argsort(-areas)
    label_map = np.zeros(masks.shape[-2:], dtype=np.uint16)
    source_for_id = {}
    for new_id, source_index in enumerate(order, start=1):
        label_map[masks[source_index]] = new_id
        source_for_id[new_id] = source_index

    compact = np.zeros_like(label_map)
    records = []
    compact_id = 0
    height, width = label_map.shape
    for old_id in range(1, len(order) + 1):
        ys, xs = np.where(label_map == old_id)
        if not len(xs):
            continue
        compact_id += 1
        compact[label_map == old_id] = compact_id
        source_index = source_for_id[old_id]
        source_meta = metadata[source_index]
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        records.append(
            {
                "id": compact_id,
                "predicted_iou": float(source_meta[0]),
                "stability_score": float(source_meta[1]),
                "area_ratio": float(len(xs)) / float(height * width),
                "center_x": (x0 + x1) / (2.0 * width),
                "center_y": (y0 + y1) / (2.0 * height),
                "box_width": (x1 - x0) / float(width),
                "box_height": (y1 - y0) / float(height),
            }
        )
    return compact, records


def colorize_labels(label_map):
    preview = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    rng = np.random.default_rng(2026)
    colors = rng.integers(32, 256, size=(int(label_map.max()) + 1, 3), dtype=np.uint8)
    colors[0] = 0
    for region_id in range(1, int(label_map.max()) + 1):
        preview[label_map == region_id] = colors[region_id]
    return preview


def save_indexed_mask(label_map, mask_path):
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(label_map.astype(np.uint16), mode="I;16").save(mask_path)


@torch.inference_mode()
def precompute(args):
    device = torch.device(args.device)
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    images = list_images(input_dir, recursive=args.recursive)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No images found in: {input_dir}")

    print("SAM input: original images (no enhancement preprocessing)")

    extractor = OnlineSAMRegionExtractor(
        checkpoint=args.sam_checkpoint,
        sam_repo=args.sam_repo,
        device=args.sam_device,
        points_per_side=args.sam_points_per_side,
        points_per_batch=args.sam_points_per_batch,
        pred_iou_thresh=args.sam_pred_iou_thresh,
        stability_score_thresh=args.sam_stability_thresh,
        min_mask_region_area=args.sam_min_region_area,
        max_regions=args.max_regions,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        duplicate_iou=args.duplicate_iou,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "mask_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image",
                "mask",
                "width",
                "height",
                "regions",
                "background_ratio",
                "seconds",
            ],
        )
        writer.writeheader()
        for image_path in tqdm(images, desc="Precomputing SAM masks"):
            relative_path = image_path.relative_to(input_dir)
            mask_path = output_dir / relative_path.with_suffix(".png")
            json_path = output_dir / relative_path.with_suffix(".json")
            if args.skip_existing and mask_path.is_file() and json_path.is_file():
                with Image.open(mask_path) as existing_mask:
                    label_map = np.asarray(existing_mask, dtype=np.uint16)
                with json_path.open("r", encoding="utf-8") as json_file:
                    records = json.load(json_file).get("regions", [])
                writer.writerow(
                    {
                        "image": str(image_path),
                        "mask": str(mask_path),
                        "width": label_map.shape[1],
                        "height": label_map.shape[0],
                        "regions": len(records),
                        "background_ratio": f"{float((label_map == 0).mean()):.6f}",
                        "seconds": "0.0000",
                    }
                )
                continue

            started = time.time()
            with Image.open(image_path) as image:
                tensor = image_to_tensor(image).unsqueeze(0).to(device)
            masks, metadata, valid, _ = extractor.extract_batch(tensor)
            label_map, records = resolve_overlaps(
                masks[0],
                metadata[0],
                valid[0],
            )
            save_indexed_mask(label_map, mask_path)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with json_path.open("w", encoding="utf-8") as json_file:
                json.dump(
                    {
                        "source": str(image_path),
                        "width": int(label_map.shape[1]),
                        "height": int(label_map.shape[0]),
                        "sam_input": "original_image",
                        "overlap_rule": "small_regions_override_large_regions",
                        "regions": records,
                    },
                    json_file,
                    ensure_ascii=False,
                    indent=2,
                )
            if args.save_preview:
                preview_path = output_dir / "_preview" / relative_path.with_suffix(".png")
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(colorize_labels(label_map), mode="RGB").save(preview_path)

            writer.writerow(
                {
                    "image": str(image_path),
                    "mask": str(mask_path),
                    "width": label_map.shape[1],
                    "height": label_map.shape[0],
                    "regions": len(records),
                    "background_ratio": f"{float((label_map == 0).mean()):.6f}",
                    "seconds": f"{time.time() - started:.4f}",
                }
            )
            csv_file.flush()
    print(f"Done: {len(images)} images")
    print(f"Indexed masks: {output_dir}")
    print(f"Summary: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute uint16 indexed SAM region maps"
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Input image folder. Default: /root/sqwu/UIE-Net/data/RESIDE/test/input",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output folder for .png masks, .json metadata, and mask_summary.csv. "
        "Default: /root/sqwu/UIE-Net/data/RESIDE/test/mask",
    )
    parser.add_argument("--sam-repo", default=str(DEFAULT_SAM_REPO))
    parser.add_argument("--sam-checkpoint", default=str(DEFAULT_SAM_CHECKPOINT))
    parser.add_argument("--sam-device", default="cuda")
    parser.add_argument("--sam-points-per-side", type=int, default=16)
    parser.add_argument("--sam-points-per-batch", type=int, default=64)
    parser.add_argument("--sam-pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--sam-stability-thresh", type=float, default=0.92)
    parser.add_argument("--sam-min-region-area", type=int, default=100)
    parser.add_argument("--max-regions", type=int, default=32)
    parser.add_argument("--min-area-ratio", type=float, default=0.0005)
    parser.add_argument("--max-area-ratio", type=float, default=0.98)
    parser.add_argument("--duplicate-iou", type=float, default=0.92)
    parser.add_argument("--save-preview", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


if __name__ == "__main__":
    precompute(parse_args())
