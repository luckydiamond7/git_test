import torch
from src.core import register
from src.zoo.dfine.dfine_decoder import DFINETransformer
from D_FINE_N_UIE_Ours_N_5.model import N5Decoder


@register()
class A05Decoder(N5Decoder):
    def __init__(self, num_classes=4, eval_spatial_size=None):
        super().__init__(num_classes=num_classes, eval_spatial_size=eval_spatial_size)

    def _get_encoder_input(self, feats):
        memory, shapes = DFINETransformer._get_encoder_input(self, feats)
        if self.training:
            self.fine_heatmap = self.fine_objectness(feats[0])
        return memory, shapes

    _get_decoder_input = DFINETransformer._get_decoder_input

    def _select_topk(self, memory, outputs_logits, outputs_anchors_unact, topk):
        valid = outputs_anchors_unact.isfinite().all(dim=-1)
        if memory.shape[1] < topk:
            raise ValueError("Insufficient feature cells for 300 distinct queries")
        torch._assert_async((valid.sum(dim=1) >= topk).all(), "Insufficient valid anchors for Top-300")
        scores = outputs_logits.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        return DFINETransformer._select_topk(self, memory, scores, outputs_anchors_unact, topk)
