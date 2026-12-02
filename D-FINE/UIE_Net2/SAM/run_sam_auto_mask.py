"""Run SAM automatic mask generation on one image.

Example:
    python run_sam_auto_mask.py \
        --input /path/to/image.jpg \
        --output-dir outputs \
        --device cuda
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


SAM_ROOT = Path(__file__).resolve().parent
SAM_REPO = SAM_ROOT / "segment-anything"
if str(SAM_REPO) not in sys.path:
    sys.path.insert(0, str(SAM_REPO))

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # noqa: E402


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


def main():
    parser = argparse.ArgumentParser(description="SAM automatic mask generation")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument(
        "--checkpoint",
        default=str(SAM_ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"),
        help="SAM checkpoint path",
    )
    parser.add_argument("--model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--points-per-side", type=int, default=24)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--stability-score-thresh", type=float, default=0.92)
    parser.add_argument("--min-mask-region-area", type=int, default=100)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = SAM_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam.to(device=args.device)
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )

    masks = mask_generator.generate(image_rgb)
    masks = sorted(masks, key=lambda item: item["area"], reverse=True)

    stem = input_path.stem
    overlay_rgb = draw_masks(image_rgb, masks)
    union_mask = build_union_mask(masks, image_rgb.shape)

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_dir / f"{stem}_sam_overlay.png"), overlay_bgr)
    cv2.imwrite(str(output_dir / f"{stem}_sam_union_mask.png"), union_mask)

    print(f"input: {input_path}")
    print(f"masks: {len(masks)}")
    print(f"overlay: {output_dir / f'{stem}_sam_overlay.png'}")
    print(f"union_mask: {output_dir / f'{stem}_sam_union_mask.png'}")


if __name__ == "__main__":
    main()
