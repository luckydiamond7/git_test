"""Paired and input-only image datasets for Lite UIE."""

from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


class PairedImageDataset(Dataset):
    def __init__(self, input_dir, target_dir, resize=256):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.input_paths = find_images(self.input_dir)
        if not self.input_paths:
            raise RuntimeError(f"No input images found in: {self.input_dir}")

        missing = [path.name for path in self.input_paths if not (self.target_dir / path.name).is_file()]
        if missing:
            examples = ", ".join(missing[:5])
            raise FileNotFoundError(
                f"{len(missing)} paired targets are missing from {self.target_dir}; examples: {examples}"
            )
        self.transform = transforms.Compose(
            [transforms.Resize((resize, resize)), transforms.ToTensor()]
        )

    def __getitem__(self, index):
        input_path = self.input_paths[index]
        target_path = self.target_dir / input_path.name
        with Image.open(input_path) as image:
            input_tensor = self.transform(image.convert("RGB"))
        with Image.open(target_path) as image:
            target_tensor = self.transform(image.convert("RGB"))
        return input_tensor, target_tensor, input_path.name

    def __len__(self):
        return len(self.input_paths)


def build_paired_loader(
    input_dir,
    target_dir,
    resize,
    batch_size,
    num_workers,
    shuffle,
):
    dataset = PairedImageDataset(input_dir, target_dir, resize)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

