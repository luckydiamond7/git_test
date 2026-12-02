"""Online SAM ViT-H region extraction and quality-aware region selection."""

import sys
from pathlib import Path

import numpy as np
import torch


SAM_ROOT = Path(__file__).resolve().parent
DEFAULT_SAM_REPO = SAM_ROOT / "segment-anything"
DEFAULT_SAM_CHECKPOINT = SAM_ROOT / "checkpoints" / "sam_vit_h_4b8939.pth"


def _mask_iou(mask_a, mask_b):
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection) / max(float(union), 1.0)


def _region_score(item):
    area_ratio = float(item["area_ratio"])
    scale_balance = 0.5 + min(np.sqrt(max(area_ratio, 0.0)), 0.5)
    return (
        float(item["predicted_iou"])
        * float(item["stability_score"])
        * scale_balance
    )


def select_regions(
    regions,
    image_shape,
    max_regions=32,
    min_area_ratio=0.0005,
    max_area_ratio=0.98,
    duplicate_iou=0.92,
):
    """Filter duplicates while retaining small, medium, and large regions."""

    height, width = image_shape
    image_area = float(height * width)
    candidates = []
    for region in regions:
        area_ratio = float(region["area"]) / max(image_area, 1.0)
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        item = dict(region)
        item["area_ratio"] = area_ratio
        candidates.append(item)

    candidates.sort(key=_region_score, reverse=True)
    deduplicated = []
    for item in candidates:
        if any(
            _mask_iou(item["segmentation"], kept["segmentation"]) >= duplicate_iou
            for kept in deduplicated
        ):
            continue
        deduplicated.append(item)

    if max_regions <= 0 or len(deduplicated) <= max_regions:
        return deduplicated

    scale_groups = [
        [item for item in deduplicated if item["area_ratio"] < 0.03],
        [
            item
            for item in deduplicated
            if 0.03 <= item["area_ratio"] < 0.20
        ],
        [item for item in deduplicated if item["area_ratio"] >= 0.20],
    ]
    selected = []
    while len(selected) < max_regions and any(scale_groups):
        for group in scale_groups:
            if group and len(selected) < max_regions:
                selected.append(group.pop(0))
    return selected


class OnlineSAMRegionExtractor:
    """Run frozen SAM online and return padded region tensors for a batch."""

    META_DIM = 7

    def __init__(
        self,
        checkpoint=DEFAULT_SAM_CHECKPOINT,
        sam_repo=DEFAULT_SAM_REPO,
        device="cuda",
        points_per_side=16,
        points_per_batch=64,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
        min_mask_region_area=100,
        max_regions=32,
        min_area_ratio=0.0005,
        max_area_ratio=0.98,
        duplicate_iou=0.92,
    ):
        checkpoint = Path(checkpoint)
        sam_repo = Path(sam_repo)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
        if not sam_repo.is_dir():
            raise FileNotFoundError(f"Segment Anything repository not found: {sam_repo}")
        if str(sam_repo) not in sys.path:
            sys.path.insert(0, str(sam_repo))

        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

        self.device = torch.device(device)
        self.max_regions = int(max_regions)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.duplicate_iou = float(duplicate_iou)

        sam = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
        sam.to(device=self.device)
        sam.eval()
        for parameter in sam.parameters():
            parameter.requires_grad_(False)
        self.sam = sam
        self.generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
            output_mode="binary_mask",
        )

    def extract_batch(self, images):
        """Extract regions from BCHW RGB tensors in [0, 1]."""

        target_device = images.device
        batch_regions = []
        counts = []
        height, width = images.shape[-2:]

        for image in images.detach().float().cpu():
            image_uint8 = (
                image.clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .byte()
                .permute(1, 2, 0)
                .numpy()
            )
            regions = self.generator.generate(image_uint8)
            regions = select_regions(
                regions,
                image_shape=(height, width),
                max_regions=self.max_regions,
                min_area_ratio=self.min_area_ratio,
                max_area_ratio=self.max_area_ratio,
                duplicate_iou=self.duplicate_iou,
            )
            if not regions:
                regions = [
                    {
                        "segmentation": np.ones((height, width), dtype=bool),
                        "predicted_iou": 0.5,
                        "stability_score": 0.5,
                        "area_ratio": 1.0,
                        "bbox": [0.0, 0.0, float(width), float(height)],
                    }
                ]
            batch_regions.append(regions)
            counts.append(len(regions))

        region_count = max(counts)
        masks = torch.zeros(
            len(batch_regions),
            region_count,
            height,
            width,
            dtype=torch.float32,
        )
        metadata = torch.zeros(
            len(batch_regions),
            region_count,
            self.META_DIM,
            dtype=torch.float32,
        )
        valid = torch.zeros(
            len(batch_regions),
            region_count,
            dtype=torch.bool,
        )

        for batch_index, regions in enumerate(batch_regions):
            for region_index, region in enumerate(regions):
                masks[batch_index, region_index] = torch.from_numpy(
                    np.asarray(region["segmentation"], dtype=np.float32)
                )
                x, y, box_width, box_height = region["bbox"]
                metadata[batch_index, region_index] = torch.tensor(
                    [
                        float(region["predicted_iou"]),
                        float(region["stability_score"]),
                        float(region["area_ratio"]),
                        (float(x) + 0.5 * float(box_width)) / max(width, 1),
                        (float(y) + 0.5 * float(box_height)) / max(height, 1),
                        float(box_width) / max(width, 1),
                        float(box_height) / max(height, 1),
                    ],
                    dtype=torch.float32,
                )
                valid[batch_index, region_index] = True

        return (
            masks.to(target_device, non_blocking=True),
            metadata.to(target_device, non_blocking=True),
            valid.to(target_device, non_blocking=True),
            counts,
        )
