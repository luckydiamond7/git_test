"""Frozen SAM preprocessing for the unmodified D-FINE detector."""

import hashlib
from pathlib import Path

import torch

from D_FINE_N_UIE_Ours_Baseline_join.sam_region_enhance_net import SAMRegionEnhanceNet


class FrozenSAM:
    def __init__(self, path, device):
        path = Path(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            stream.seek(0)
            checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
        config = checkpoint.get("model_config", {})
        if config.get("type", "SAMRegionEnhanceNet") != "SAMRegionEnhanceNet":
            raise ValueError(f"Unexpected SAM checkpoint type: {path}")
        enhancer = SAMRegionEnhanceNet(width=config.get("width", 8))
        enhancer.load_state_dict(checkpoint["state_dict"], strict=True)
        self.network = enhancer.requires_grad_(False).eval().to(device)
        self.identity = {"path": str(path), "sha256": digest.hexdigest()}
        self.device = device
        print(f"Loaded frozen SAM: {self.identity}", flush=True)

    @torch.no_grad()
    def __call__(self, images, labels):
        images = images.to(self.device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(self.device, dtype=torch.long, non_blocking=True)
        if images.ndim != 4 or images.shape[1] != 3 or labels.shape != images.shape[:1] + images.shape[2:]:
            raise ValueError(f"Expected RGB BCHW and aligned BHW regions, got {images.shape}, {labels.shape}")
        with torch.autocast(device_type=self.device.type, enabled=False):
            enhanced = self.network(images, labels)
        if enhanced.shape != images.shape:
            raise RuntimeError(f"SAM changed image shape: {images.shape} -> {enhanced.shape}")
        return enhanced.clamp(0, 1)


class EnhancedLoader:
    """Run GPU preprocessing in the training process, after CPU transforms/collation."""

    def __init__(self, loader, enhancer):
        self.loader = loader
        self.enhancer = enhancer

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for images, targets in self.loader:
            labels = torch.stack([target.pop("sam_labels") for target in targets])
            yield self.enhancer(images, labels), targets
