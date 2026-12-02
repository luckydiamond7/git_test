"""E0 performs the same RGB transforms, without opening any SAM file."""
from pathlib import Path
import json
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from src.core import register
from src.data.dataloader import BatchImageCollateFunction
from D_FINE_N_UIE_Ours_6.enhancement_data import RegionDataset
from D_FINE_N_UIE_Ours_6.region_data import Ours6SAMCocoDetection
from .components import single_region


@register()
class AblationSAMCocoDetection(Ours6SAMCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, return_masks=False,
                 remap_mscoco_category=False, region_dir=None):
        super().__init__(img_folder, ann_file, transforms, return_masks,
                         remap_mscoco_category, region_dir)
        self.checked_regions = set()

    def load_item(self, idx):
        path = Path(self.img_folder) / self.coco.loadImgs(self.ids[idx])[0]['file_name']
        try:
            image, target = super().load_item(idx)
            if idx not in self.checked_regions:
                directory = Path(self.region_dir) if self.region_dir else path.parent.with_name(path.parent.name + '-regions')
                metadata = json.loads((directory / 'regions' / (path.stem + '.json')).read_text())
                labels = target['sam_labels'].numpy().squeeze(0)
                for region in metadata['regions']:
                    rle = region['segmentation_rle']
                    counts = np.asarray(rle['counts'], dtype=np.int64)
                    if rle['size'] != list(labels.shape) or (counts < 0).any() or counts.sum() != labels.size:
                        raise ValueError('Invalid region RLE')
                    decoded = np.repeat(np.arange(len(counts)) % 2, counts).reshape(labels.shape, order='F')
                    if not np.array_equal(decoded.astype(bool), labels == region['id']):
                        raise ValueError('JSON RLE / indexed mask mismatch')
                self.checked_regions.add(idx)
            return image, target
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f'Detection SAM sample {path}: {exc}') from exc


@register()
class E0BatchImageCollateFunction(BatchImageCollateFunction):
    def __init__(self, stop_epoch=None, ema_restart_decay=.9999,
                 base_size=640, base_size_repeat=None):
        super().__init__(stop_epoch, ema_restart_decay, base_size, base_size_repeat)

    def __call__(self, items):
        images, targets = super().__call__(items)
        labels = single_region(images)
        for target, label in zip(targets, labels):
            target['sam_labels'] = label
        return images, targets


class GlobalPairDataset(Dataset):
    """RGB portion of Ours_6 RegionDataset, with identical interpolation/RNG."""
    def __init__(self, input_dir, target_dir, resize, augment=False):
        self.input_dir, self.target_dir = Path(input_dir), Path(target_dir)
        self.resize, self.augment = resize, augment
        self.files = sorted(p for p in self.input_dir.iterdir()
                            if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
        if not self.files:
            raise ValueError(f'No input images: {input_dir}')
        for p in self.files:
            if not (self.target_dir / p.name).is_file():
                raise FileNotFoundError(self.target_dir / p.name)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        p = self.files[index]
        with Image.open(p) as im:
            image = im.convert('RGB')
        with Image.open(self.target_dir / p.name) as im:
            target = im.convert('RGB')
        if image.size != target.size:
            raise ValueError(f'Input/target dimensions disagree: {p}')
        if self.resize:
            image = image.resize((self.resize, self.resize), Image.Resampling.BILINEAR)
            target = target.resize(image.size, Image.Resampling.BILINEAR)
        x, y = np.array(image, dtype=np.float32) / 255, np.array(target, dtype=np.float32) / 255
        if self.augment:
            if random.random() < .5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < .5:
                x, y = x[::-1], y[::-1]
            k = random.randrange(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
        return (torch.from_numpy(x.copy()).permute(2, 0, 1),
                torch.from_numpy(y.copy()).permute(2, 0, 1), p.name)


def global_pair_collate(items):
    images = torch.stack([item[0] for item in items])
    return images, torch.stack([item[1] for item in items]), single_region(images), [item[2] for item in items]


class StrictRegionDataset(RegionDataset):
    def __getitem__(self, index):
        try:
            result = super().__getitem__(index)
            if not (result[2] > 0).any():
                raise ValueError('No valid SAM region')
            return result
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f'LSUI SAM sample {self.files[index]}: {exc}') from exc
