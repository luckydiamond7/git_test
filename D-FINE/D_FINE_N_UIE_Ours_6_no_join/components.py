"""Independent enhancement/detection pipeline and paired-data components."""

from pathlib import Path

import torch

import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.utils import save_image
from .sam_region_enhance_net import SAMRegionEnhanceNet
from .enhancement_data import RegionDataset
from .uie_objective import SAMEnhancementLoss


def build_sam_uie_from_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("model_config", {})
    if config.get("type", "SAMRegionEnhanceNet") != "SAMRegionEnhanceNet":
        raise ValueError("Expected SAMRegionEnhanceNet checkpoint")
    model = SAMRegionEnhanceNet(width=config.get("width", 8))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    print(f"Loaded SAMRegionEnhanceNet: {checkpoint_path}, epoch={checkpoint.get('epoch')}, best_psnr={checkpoint.get('best_psnr')}")
    return model


def build_paired_loader(input_dir, target_dir, resize, batch_size, num_workers,
                        distributed, shuffle=True, region_dir=None):
    region_dir = region_dir or Path(input_dir).parent / "input-regions"
    dataset = RegionDataset(input_dir, target_dir, region_dir, resize, augment=False)
    sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed and dist.is_available() and dist.is_initialized() else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False)


def build_uie_loss(device, region_weight=0.2, vgg_weight=1.0):
    return SAMEnhancementLoss(device, region_weight, vgg_weight).to(device)


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


class IndependentUIEDetector(nn.Module):
    """SAM UIE -> N_5 pipeline with detached detection input."""

    def __init__(
        self,
        enhancer,
        detector,
        preview_dir=None,
        train_preview_interval=500,
        preview_count=4,
    ):
        super().__init__()
        self.enhancer = enhancer
        self.detector = detector
        self.preview_dir = Path(preview_dir) if preview_dir else None
        self.train_preview_interval = train_preview_interval
        self.preview_count = preview_count
        self._preview_mode = "train"
        self._preview_epoch = -1
        self._train_forward_count = 0
        self._eval_preview_count = 0

    def set_preview_context(self, mode, epoch):
        self._preview_mode = mode
        self._preview_epoch = epoch
        self._eval_preview_count = 0

    def _save_preview(self, original, enhanced):
        if self.preview_dir is None or self.preview_count <= 0 or not is_main_process():
            return
        if self.training:
            should_save = (
                self.train_preview_interval > 0
                and self._train_forward_count % self.train_preview_interval == 0
            )
            index = self._train_forward_count
        else:
            should_save = self._eval_preview_count < self.preview_count
            index = self._eval_preview_count

        if should_save:
            output_dir = (
                self.preview_dir / self._preview_mode / f"epoch_{self._preview_epoch:04d}"
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            count = min(self.preview_count, original.shape[0])
            original = original[:count].detach().float().cpu().clamp(0, 1)
            enhanced = enhanced[:count].detach().float().cpu().clamp(0, 1)
            for sample_index in range(count):
                save_image(
                    original[sample_index],
                    output_dir / f"input_{index:06d}_{sample_index:02d}.png",
                    padding=0,
                )
                save_image(
                    enhanced[sample_index],
                    output_dir / f"enhanced_{index:06d}_{sample_index:02d}.png",
                    padding=0,
                )
            save_image(
                torch.cat([original, enhanced]),
                output_dir / f"comparison_{index:06d}.png",
                nrow=count,
                padding=2,
            )
        if self.training:
            self._train_forward_count += 1
        else:
            self._eval_preview_count += 1

    def enhance(self, image, labels):
        # Match standalone SAM training precision; scatter reductions may overflow fp16.
        with torch.autocast(device_type=image.device.type, enabled=False):
            return self.enhancer(image.float(), labels.long())

    def forward(self, samples, targets=None, uie_inputs=None, independent_train=False,
                sam_labels=None, uie_labels=None):
        if sam_labels is None and targets is not None:
            sam_labels = torch.stack([t["sam_labels"] for t in targets])
        if sam_labels is None:
            raise ValueError("SAM labels are required for detection (no background fallback)")
        with torch.no_grad():
            enhanced = self.enhance(samples, sam_labels).detach()
        if enhanced.shape[-2:] != samples.shape[-2:]:
            raise RuntimeError(
                f"SAM UIE changed detector size: {samples.shape[-2:]} -> "
                f"{enhanced.shape[-2:]}"
            )
        enhanced = enhanced.clamp(0.0, 1.0)
        self._save_preview(samples, enhanced)
        detection_outputs = self.detector(enhanced, targets=targets)
        if not independent_train:
            return detection_outputs
        if uie_inputs is None:
            raise ValueError("uie_inputs are required during independent training")
        if uie_labels is None:
            raise ValueError("SAM labels are required for LSUI supervision")
        uie_outputs = self.enhance(uie_inputs, uie_labels)
        if uie_outputs.shape[-2:] != uie_inputs.shape[-2:]:
            raise RuntimeError(
                f"SAM UIE changed paired-training size: {uie_inputs.shape[-2:]} -> "
                f"{uie_outputs.shape[-2:]}"
            )
        return detection_outputs, uie_outputs


