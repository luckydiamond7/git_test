"""Baseline detector with exactly six dense pointwise convolutions factored."""
import torch
from torch import nn
from src.core import register
from src.zoo.dfine.dfine import DFINE
from D_FINE_N_UIE_Ours_N_5.low_rank import LowRankPointwise

TARGET_RANKS = {
    "backbone.stages.2.blocks.1.aggregation.0.conv": 96,
    "backbone.stages.2.blocks.1.aggregation.1.conv": 96,
    "backbone.stages.3.blocks.0.aggregation.0.conv": 128,
    "backbone.stages.3.blocks.0.aggregation.1.conv": 128,
    "encoder.input_proj.0.conv": 64,
    "encoder.input_proj.1.conv": 64,
}


@register()
class A02DFINE(DFINE):
    def __init__(self, backbone, encoder, decoder):
        super().__init__(backbone, encoder, decoder)
        # Preserve the baseline RNG stream for all subsequent initialization.
        with torch.random.fork_rng(devices=[]):
            for name, rank in TARGET_RANKS.items():
                parent = self.get_submodule(name.rsplit(".", 1)[0])
                conv = parent.conv
                if not (isinstance(conv, nn.Conv2d) and conv.kernel_size == (1, 1)
                        and conv.stride == (1, 1) and conv.padding == (0, 0)
                        and conv.groups == 1 and conv.bias is None):
                    raise ValueError(f"Unexpected baseline pointwise layer: {name}")
                parent.conv = LowRankPointwise(conv.in_channels, conv.out_channels, rank)
