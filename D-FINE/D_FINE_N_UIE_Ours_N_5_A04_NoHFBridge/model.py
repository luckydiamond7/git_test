import torch
from src.core import register
from src.zoo.dfine.hybrid_encoder import HybridEncoder
from src.zoo.dfine.dfine_decoder import DFINETransformer
from D_FINE_N_UIE_Ours_N_5.model import N5Encoder


@register()
class A04Encoder(N5Encoder):
    def __init__(self, eval_spatial_size=None):
        super().__init__(eval_spatial_size=eval_spatial_size)
        del self.bridge
        self.out_channels = [128, 128]
        self.out_strides = [16, 32]

    def forward(self, feats):
        return HybridEncoder.forward(self, feats[-2:])


@register()
class A04Decoder(DFINETransformer):
    __share__ = ["num_classes", "eval_spatial_size"]

    def __init__(self, num_classes=4, eval_spatial_size=None):
        super().__init__(num_classes=num_classes, hidden_dim=128, num_queries=300,
                         feat_channels=[128, 128], feat_strides=[16, 32], num_levels=2,
                         num_points=[6, 6], nhead=8, num_layers=3, dim_feedforward=512,
                         eval_spatial_size=eval_spatial_size)

    def _select_topk(self, memory, outputs_logits, outputs_anchors_unact, topk):
        valid = outputs_anchors_unact.isfinite().all(dim=-1)
        if memory.shape[1] < topk:
            raise ValueError("Insufficient feature cells for 300 distinct queries")
        torch._assert_async((valid.sum(dim=1) >= topk).all(), "Insufficient valid anchors for Top-300")
        scores = outputs_logits.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        return DFINETransformer._select_topk(self, memory, scores, outputs_anchors_unact, topk)
