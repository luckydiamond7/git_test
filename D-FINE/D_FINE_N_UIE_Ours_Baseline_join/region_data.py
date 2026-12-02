import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from src.core import register
from src.data.dataset.coco_dataset import CocoDetection
from src.data.dataloader import BatchImageCollateFunction
from src.data._misc import Mask
from torchvision.transforms.v2 import SanitizeBoundingBoxes


def load_region_labels(image_path, region_dir=None):
    image_path = Path(image_path)
    region_dir = Path(region_dir) if region_dir else image_path.parent.with_name(image_path.parent.name + "-regions")
    metadata = json.loads((region_dir / "regions" / (image_path.stem + ".json")).read_text())
    labels = np.array(Image.open(region_dir / metadata["mask"]), dtype=np.int64)
    if labels.shape != (metadata["height"], metadata["width"]):
        raise ValueError(f"SAM dimensions disagree: {image_path}")
    valid = {0} | {r["id"] for r in metadata["regions"]}
    if not set(np.unique(labels)).issubset(valid) or not (labels > 0).any():
        raise ValueError(f"Invalid/empty SAM regions: {image_path}")
    return torch.from_numpy(labels.copy()).long()


class PreserveSAMSanitize(torch.nn.Module):
    # SAM regions are independent of detection instances and must not be filtered by box validity.
    def __init__(self, sanitize):
        super().__init__()
        self.sanitize = sanitize

    def forward(self, sample):
        image, target, dataset = sample
        labels = target.pop("sam_labels")
        image, target, dataset = self.sanitize((image, target, dataset))
        target["sam_labels"] = labels
        return image, target, dataset


@register()
class BaselineJoinSAMCocoDetection(CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(self, img_folder, ann_file, transforms, return_masks=False,
                 remap_mscoco_category=False, region_dir=None):
        super().__init__(img_folder, ann_file, transforms, return_masks, remap_mscoco_category)
        self.region_dir = region_dir
        if self._transforms is not None:
            self._transforms.transforms = [PreserveSAMSanitize(t) if isinstance(t, SanitizeBoundingBoxes) else t
                                           for t in self._transforms.transforms]

    def load_item(self, idx):
        image, target = super().load_item(idx)
        labels = load_region_labels(target["image_path"], self.region_dir)
        if labels.shape != (image.height, image.width):
            raise ValueError(f"RGB/SAM dimensions disagree: {target['image_path']}")
        target["sam_labels"] = Mask(labels[None])
        return image, target

    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)
        labels = target["sam_labels"].as_subclass(torch.Tensor).squeeze(0).long()
        if tuple(labels.shape) != tuple(image.shape[-2:]):
            raise ValueError("Transformed RGB/SAM dimensions disagree")
        # Compact membership IDs while preserving background ID 0.
        ids, inverse = labels.unique(sorted=True, return_inverse=True)
        target["sam_labels"] = inverse.reshape(labels.shape) + int(ids[0] != 0)
        return image, target


@register()
class BaselineJoinSAMBatchImageCollateFunction(BatchImageCollateFunction):
    def __init__(self, stop_epoch=None, ema_restart_decay=.9999, base_size=640, base_size_repeat=None):
        super().__init__(stop_epoch, ema_restart_decay, base_size, base_size_repeat)

    def __call__(self, items):
        images, targets = super().__call__(items)
        for target in targets:
            labels = target["sam_labels"]
            if tuple(labels.shape) != tuple(images.shape[-2:]):
                labels = F.interpolate(labels[None, None].float(), size=images.shape[-2:], mode="nearest")[0, 0].long()
            target["sam_labels"] = labels
        return images, targets

