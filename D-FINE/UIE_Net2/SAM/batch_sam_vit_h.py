"""Batch run SAM ViT-H automatic mask generation on an input folder.

Default paths are set for:
    /root/autodl-tmp/lite_uie_enhancement/SAM

Example:
    python batch_sam_vit_h.py \
        --input-dir /root/autodl-tmp/lite_uie_enhancement/data/LSUI/input \
        --output-dir outputs/vit_h_input
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


SAM_ROOT = Path(__file__).resolve().parent
SAM_REPO = SAM_ROOT / "segment-anything"
if str(SAM_REPO) not in sys.path:
    sys.path.insert(0, str(SAM_REPO))

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(input_dir, recursive):
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def draw_masks(image, masks):
    overlay = image.copy()
    rng = random.Random(42)
    for mask_data in masks:
        mask = mask_data["segmentation"]
        color = np.array(
            [rng.randint(32, 255), rng.randint(32, 255), rng.randint(32, 255)],
            dtype=np.uint8,
        )
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)
    return overlay


def build_union_mask(masks, shape):
    union = np.zeros(shape[:2], dtype=np.uint8)
    for mask_data in masks:
        union[mask_data["segmentation"]] = 255
    return union


def relative_same_name_path(image_path, input_dir):
    return image_path.relative_to(input_dir)


def process_one(image_path, input_dir, output_dir, mask_generator):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    masks = mask_generator.generate(image_rgb)
    masks = sorted(masks, key=lambda item: item["area"], reverse=True)

    overlay_rgb = draw_masks(image_rgb, masks)
    union_mask = build_union_mask(masks, image_rgb.shape)
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

    overlay_path = output_dir / "overlay" / relative_same_name_path(image_path, input_dir)
    union_path = output_dir / "union_mask" / relative_same_name_path(image_path, input_dir)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    union_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(overlay_path), overlay_bgr)
    cv2.imwrite(str(union_path), union_mask)

    return {
        "image": str(image_path),
        "width": image_rgb.shape[1],
        "height": image_rgb.shape[0],
        "masks": len(masks),
        "overlay": str(overlay_path),
        "union_mask": str(union_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Batch SAM ViT-H automatic mask generation")
    parser.add_argument(
        "--input-dir",
        default="/root/autodl-tmp/lite_uie_enhancement/data/LSUI/input",
        help="Input image folder",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/vit_h_input",
        help="Output folder. Relative paths are resolved under the SAM folder.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(SAM_ROOT / "checkpoints" / "sam_vit_h_4b8939.pth"),
        help="SAM ViT-H checkpoint path",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--stability-score-thresh", type=float, default=0.92)
    parser.add_argument("--min-mask-region-area", type=int, default=100)
    parser.add_argument("--recursive", action="store_true", help="Recursively scan input folder")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N images")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = SAM_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(input_dir, args.recursive)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No images found in: {input_dir}")

    print(f"input_dir: {input_dir}")
    print(f"output_dir: {output_dir}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"device: {args.device}")
    print(f"images: {len(images)}")

    sam = sam_model_registry["vit_h"](checkpoint=args.checkpoint)
    sam.to(device=args.device)
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )

    csv_path = output_dir / "sam_vit_h_results.csv"
    start_time = time.time()
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["image", "width", "height", "masks", "overlay", "union_mask"],
        )
        writer.writeheader()

        for index, image_path in enumerate(images, start=1):
            item_start = time.time()
            result = process_one(image_path, input_dir, output_dir, mask_generator)
            writer.writerow(result)
            csv_file.flush()
            elapsed = time.time() - item_start
            print(
                f"[{index}/{len(images)}] {image_path.name} "
                f"masks={result['masks']} time={elapsed:.2f}s"
            )

    print(f"done: {len(images)} images")
    print(f"summary_csv: {csv_path}")
    print(f"total_time: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
