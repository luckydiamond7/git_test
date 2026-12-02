"""CPU-only structure, checkpoint and one-batch checks for UIE_Net."""

import sys
from pathlib import Path

import torch


UIE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = UIE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from UIE_Net.dataset import PairedImageDataset  # noqa: E402
from UIE_Net.model import LiteUIEEnhancer, load_enhancer  # noqa: E402


def main():
    data_root = UIE_ROOT / "data" / "LSUI"
    expected = {"train": 1000, "val": 200, "test": 500}
    for split, count in expected.items():
        dataset = PairedImageDataset(
            data_root / split / "input",
            data_root / split / "target",
            resize=64,
        )
        assert len(dataset) == count, (split, len(dataset), count)
        image, target, name = dataset[0]
        assert image.shape == target.shape == (3, 64, 64)
        print(f"PASS {split}: {len(dataset)} pairs; first={name}")

    model = LiteUIEEnhancer().eval()
    sample = torch.rand(2, 3, 65, 97)
    with torch.inference_mode():
        output = model(sample)
    assert output.shape == sample.shape
    assert output.min() >= 0 and output.max() <= 1
    print(f"PASS model forward: {tuple(sample.shape)} -> {tuple(output.shape)}")

    checkpoint = UIE_ROOT / "snapshots" / "best_psnr.pth"
    if checkpoint.is_file():
        loaded = load_enhancer(checkpoint, "cpu")
        with torch.inference_mode():
            loaded_output = loaded(sample)
        assert loaded_output.shape == sample.shape
        print(f"PASS checkpoint: {checkpoint}")
    else:
        print(f"SKIP checkpoint test; file not found yet: {checkpoint}")


if __name__ == "__main__":
    main()

