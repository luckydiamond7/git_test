"""Lite UIE model extracted from lite_uie_dfine_v2."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class LiteUIEEnhancer(nn.Module):
    """Low-cost global color correction plus low-resolution local residual."""

    def __init__(self, hidden_channels=8, downsample_factor=4, residual_scale=0.20):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.downsample_factor = int(downsample_factor)
        self.residual_scale = float(residual_scale)

        self.local_features = nn.Sequential(
            nn.Conv2d(3, self.hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.hidden_channels,
                self.hidden_channels,
                3,
                padding=1,
                groups=self.hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(self.hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.hidden_channels, self.hidden_channels, 1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.local_head = nn.Conv2d(self.hidden_channels, 3, 1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_mlp = nn.Sequential(
            nn.Conv2d(3, self.hidden_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.hidden_channels, 6, 1),
        )

        # The original V2 identity initialization is retained exactly.
        nn.init.zeros_(self.local_head.weight)
        nn.init.zeros_(self.local_head.bias)
        nn.init.zeros_(self.global_mlp[-1].weight)
        nn.init.zeros_(self.global_mlp[-1].bias)

    def model_config(self):
        return {
            "hidden_channels": self.hidden_channels,
            "downsample_factor": self.downsample_factor,
            "residual_scale": self.residual_scale,
        }

    def forward(self, image):
        height, width = image.shape[-2:]
        low_resolution = F.interpolate(
            image,
            size=(
                max(1, height // self.downsample_factor),
                max(1, width // self.downsample_factor),
            ),
            mode="bilinear",
            align_corners=False,
        )
        local_residual = self.local_head(self.local_features(low_resolution))
        local_residual = F.interpolate(
            local_residual,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        global_parameters = self.global_mlp(self.global_pool(image))
        gain_delta, bias = global_parameters.chunk(2, dim=1)
        gain = 1.0 + self.residual_scale * torch.tanh(gain_delta)
        bias = self.residual_scale * torch.tanh(bias)
        local_residual = self.residual_scale * torch.tanh(local_residual)
        return (image * gain + bias + local_residual).clamp(0.0, 1.0)


def checkpoint_state_dict(checkpoint):
    if isinstance(checkpoint, nn.Module):
        state_dict = checkpoint.state_dict()
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    else:
        raise TypeError(f"Unsupported Lite UIE checkpoint: {type(checkpoint).__name__}")
    if isinstance(state_dict, nn.Module):
        state_dict = state_dict.state_dict()
    return {
        key.removeprefix("module.").removeprefix("enhancer."): value
        for key, value in state_dict.items()
    }


def load_enhancer(checkpoint_path, device="cpu"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Lite UIE checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    model = LiteUIEEnhancer(**model_config)
    model.load_state_dict(checkpoint_state_dict(checkpoint), strict=True)
    model = model.to(device).eval()
    epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    best_psnr = checkpoint.get("best_psnr", "unknown") if isinstance(checkpoint, dict) else "unknown"
    print(
        f"Loaded Lite UIE checkpoint: {checkpoint_path} "
        f"(epoch={epoch}, best_psnr={best_psnr}, config={model.model_config()})"
    )
    return model

