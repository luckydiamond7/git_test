from torch import nn
import torch
from src.core import register
from src.nn.backbone.hgnetv2 import HGNetv2
from D_FINE_N_UIE_Ours_N_5.model import N5Encoder


@register()
class A03Backbone(HGNetv2):
    def __init__(self, freeze_norm=False):
        super().__init__(name="B0", return_idx=[0, 1, 2, 3], freeze_at=-1,
                         freeze_norm=freeze_norm, use_lab=True, pretrained=False)
        self.out_channels = [64, 256, 512, 1024]


@register()
class A03Encoder(N5Encoder):
    def __init__(self, eval_spatial_size=None):
        super().__init__(eval_spatial_size=eval_spatial_size)
        with torch.random.fork_rng(devices=[]):
            for projection in self.input_proj:
                conv = projection.conv
                projection.conv = nn.Conv2d(conv.in_channels, conv.out_channels, 1, bias=False)
