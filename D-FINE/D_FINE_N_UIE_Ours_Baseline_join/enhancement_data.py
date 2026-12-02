import json, random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

class RegionDataset(Dataset):
    def __init__(self, input_dir, target_dir, region_dir, resize, augment=False):
        self.split, self.resize, self.augment = Path(input_dir).parent, resize, augment
        self.input_dir, self.target_dir, self.region_dir = Path(input_dir), Path(target_dir), Path(region_dir)
        self.files = sorted(p for p in self.input_dir.iterdir()
                            if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
        if not self.files:
            raise ValueError(f'No input images: {self.split}')
        for p in self.files:
            for required in [self.target_dir / p.name,
                             self.region_dir / 'regions' / (p.stem + '.json')]:
                if not required.is_file():
                    raise FileNotFoundError(required)
        self.checked = set()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        p = self.files[index]
        metadata = json.loads((self.region_dir / 'regions' / (p.stem + '.json')).read_text())
        mask_path = self.region_dir / metadata['mask']
        image = Image.open(p).convert('RGB')
        target = Image.open(self.target_dir / p.name).convert('RGB')
        labels = np.array(Image.open(mask_path), dtype=np.int64)
        if image.size != target.size or labels.shape != (image.height, image.width):
            raise ValueError(f'Input/target/mask dimensions disagree: {p}')
        if metadata['width'] != image.width or metadata['height'] != image.height:
            raise ValueError(f'JSON dimensions disagree: {p}')
        # Verify RLE against the indexed mask once per image per worker.
        if index not in self.checked:
            valid_ids = {0}
            for region in metadata['regions']:
                valid_ids.add(region['id'])
                rle = region['segmentation_rle']
                counts = np.asarray(rle['counts'], dtype=np.int64)
                if rle['size'] != list(labels.shape) or (counts < 0).any() or counts.sum() != labels.size:
                    raise ValueError(f'Invalid JSON RLE: {p}')
                decoded = np.repeat(np.arange(len(counts)) % 2, counts).reshape(labels.shape, order='F')
                if not np.array_equal(decoded.astype(bool), labels == region['id']):
                    raise ValueError(f'JSON RLE / indexed mask mismatch: {p}')
            if not set(np.unique(labels)).issubset(valid_ids):
                raise ValueError(f'Unknown mask id: {p}')
            self.checked.add(index)
        if self.resize:
            image = image.resize((self.resize, self.resize), Image.Resampling.BILINEAR)
            target = target.resize(image.size, Image.Resampling.BILINEAR)
            labels = np.array(Image.fromarray(labels.astype(np.int32)).resize(image.size, Image.Resampling.NEAREST))
        # Compact IDs; numbers encode membership, never ordinal semantic values.
        _, inverse = np.unique(labels, return_inverse=True)
        # Preserve 0 as background even if it is absent from a particular image.
        labels = inverse.reshape(labels.shape) + int(not (labels == 0).any())
        x = np.array(image, dtype=np.float32) / 255
        y = np.array(target, dtype=np.float32) / 255
        if self.augment:
            if random.random() < .5:
                x, y, labels = x[:, ::-1], y[:, ::-1], labels[:, ::-1]
            if random.random() < .5:
                x, y, labels = x[::-1], y[::-1], labels[::-1]
            k = random.randrange(4)
            x, y, labels = np.rot90(x, k), np.rot90(y, k), np.rot90(labels, k)
        return torch.from_numpy(x.copy()).permute(2, 0, 1), torch.from_numpy(y.copy()).permute(2, 0, 1), torch.from_numpy(labels.copy()).long(), p.name


