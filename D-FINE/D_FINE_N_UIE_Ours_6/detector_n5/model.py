# HybridEncoder forward adapted from D-FINE, Copyright (c) 2024 The D-FINE Authors.
"""COCO main neck plus a genuinely native P3 detector from dense HF fusion."""
import torch
from torch import nn
from torch.nn import functional as F
from src.core import register
from src.nn.backbone.hgnetv2 import HGNetv2
from src.zoo.dfine.hybrid_encoder import HybridEncoder,ConvNormLayer_fuse
from src.zoo.dfine.dfine_decoder import DFINETransformer
from .caf import CAF,CAF_Down
from .dysample import DySample
from .low_rank import LowRankPointwise
from .scale_selection import SpatialScaleSelection

ARCHITECTURE='HF_FULL_WIDTH_SVD_SPATIAL_SCALE_MAL_N5_COCO'

class DenseBottleneck(nn.Module):
    def __init__(self,c):
        super().__init__();mid=max(c//4,8)
        self.layers=nn.Sequential(ConvNormLayer_fuse(c,mid,1,1,act='silu'),
            ConvNormLayer_fuse(mid,mid,3,1,act='silu'),ConvNormLayer_fuse(mid,c,1,1))
        self.act=nn.SiLU()
    def forward(self,x):return self.act(x+self.layers(x))

class NativeHFBridge(nn.Module):
    """Pack P2 spatial phases and align HF fusion at P3 with 64-channel detail."""
    def __init__(self,width=64,projection_groups=4):
        super().__init__()
        if width!=64 or projection_groups!=4:raise ValueError('N5 uses width=64 and groups=4')
        self.width=width
        self.p3_proj=ConvNormLayer_fuse(256,width,1,1,g=projection_groups,act='silu')
        self.p4_proj=ConvNormLayer_fuse(128,width,1,1,act='silu')
        self.caf_p3=CAF([width,width],width)
        self.p2_depth=ConvNormLayer_fuse(64,64,3,1,g=64,act='silu')
        self.p2_proj=ConvNormLayer_fuse(256,width,1,1,g=4,act='silu')
        self.caf_p2=CAF([width,width],width)
        self.caf_p2.up=nn.Identity()
        self.refine_fine=DenseBottleneck(width)
        self.scale_selection=SpatialScaleSelection(width)
        self.fine_proj=ConvNormLayer_fuse(width,128,1,1,g=projection_groups,act='silu')
        self.p4_lateral=ConvNormLayer_fuse(128,width,1,1,g=2,act='silu')
        self.down_p4=CAF_Down([width,width],128)
        self.down_p4.down=nn.Conv2d(width,width,3,2,1,groups=width)
        nn.init.zeros_(self.down_p4.conv1x1.norm.weight)
    def forward(self,p2,p3,p4):
        native=self.p3_proj(p3);coarse=self.p4_proj(p4)
        semantic=self.caf_p3([native,coarse])
        detail=self.p2_depth(self.p2_proj(F.pixel_unshuffle(p2,2)))
        fused=self.refine_fine(self.caf_p2([semantic,detail])+self.scale_selection(
            [native,detail,F.interpolate(coarse,size=native.shape[-2:],mode="bilinear",align_corners=False)]))
        fine=self.fine_proj(fused)
        b,c,h,w=fine.shape
        fine=fine.reshape(b,4,c//4,h,w).transpose(1,2).reshape(b,c,h,w)
        delta4=self.down_p4([self.p4_lateral(p4),fused])
        return fine,delta4

@register()
class Ours6N5Backbone(HGNetv2):
    def __init__(self,freeze_norm=False,p4_rank=96,p5_rank=128):
        super().__init__(name='B0',return_idx=[0,1,2,3],freeze_at=-1,
                         freeze_norm=freeze_norm,use_lab=True,pretrained=False)
        self.p4_rank=p4_rank;self.p5_rank=p5_rank
        with torch.random.fork_rng(devices=[]):
            for block,rank in [(self.stages[2].blocks[1],p4_rank),(self.stages[3].blocks[0],p5_rank)]:
                for layer in block.aggregation:
                    conv=layer.conv
                    layer.conv=LowRankPointwise(conv.in_channels,conv.out_channels,rank)
        self.out_channels=[64,256,512,1024]

@register()
class Ours6N5Encoder(HybridEncoder):
    __share__=['eval_spatial_size']
    def __init__(self,eval_spatial_size=None,bridge_width=64,projection_groups=4,input_rank=64):
        super().__init__(in_channels=[512,1024],feat_strides=[16,32],hidden_dim=128,
            nhead=8,dim_feedforward=512,dropout=0.,enc_act='gelu',use_encoder_idx=[1],
            num_encoder_layers=1,expansion=.34,depth_mult=.5,eval_spatial_size=eval_spatial_size)
        with torch.random.fork_rng(devices=[]):
            self.bridge=NativeHFBridge(bridge_width,projection_groups)
            for proj in self.input_proj:
                conv=proj.conv
                proj.conv=LowRankPointwise(conv.in_channels,conv.out_channels,input_rank)
        self.out_channels=[128,128,128];self.out_strides=[8,16,32]

    def forward(self, feats):
        p2,p3,p4,p5=feats
        feats=[p4,p5]
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(src_flatten.device)

                memory: torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                )

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2.0, mode="nearest")
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1)
            )
            inner_outs.insert(0, inner_out)

        fine,delta4=self.bridge(p2,p3,inner_outs[0])
        inner_outs[0]=inner_outs[0]+delta4
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return [fine,*outs]

@register()
class Ours6N5Decoder(DFINETransformer):
    __share__=['num_classes','eval_spatial_size']
    def __init__(self,num_classes=4,eval_spatial_size=None,anchor_base=.025,
                 fine_queries=100,p3_attention_prior=.1,fine_candidate_topk=1024):
        if not 0<=fine_queries<=300:raise ValueError('fine_queries must be in [0,300]')
        if not 0<p3_attention_prior<=1:raise ValueError('p3_attention_prior must be in (0,1]')
        if fine_candidate_topk<300:raise ValueError('fine_candidate_topk must be >=300')
        self.fine_candidate_topk=fine_candidate_topk
        self.anchor_base=anchor_base;self.fine_queries=fine_queries
        self.p3_attention_prior=p3_attention_prior
        super().__init__(num_classes=num_classes,hidden_dim=128,num_queries=300,
            feat_channels=[128,128,128],feat_strides=[8,16,32],num_levels=3,
            num_points=[3,6,6],nhead=8,num_layers=3,dim_feedforward=512,
            eval_spatial_size=eval_spatial_size)
        with torch.random.fork_rng(devices=[]):
            self.fine_objectness=nn.Conv2d(128,1,1)
            nn.init.normal_(self.fine_objectness.weight,std=.01)
            nn.init.constant_(self.fine_objectness.bias,-4.59511985)
    def _generate_anchors(self,spatial_shapes=None,grid_size=None,dtype=torch.float32,device='cpu'):
        return super()._generate_anchors(spatial_shapes,self.anchor_base if grid_size is None else grid_size,dtype,device)
    def _get_encoder_input(self,feats):
        memory,shapes=super()._get_encoder_input(feats)
        self._fine_tokens=shapes[0][0]*shapes[0][1]
        self.fine_heatmap=self.fine_objectness(feats[0])
        return memory,shapes
    def _select_topk(self,memory,outputs_logits,outputs_anchors_unact,topk,fine_tokens=None):
        if self.query_select_method!='default':raise ValueError('N5 uses balanced default query selection')
        n=self._fine_tokens if fine_tokens is None else fine_tokens;score=outputs_logits.max(-1).values
        if score.shape[1]<topk:raise ValueError('Input has fewer feature cells than queries')
        coarse_count=min(topk-self.fine_queries,score.shape[1]-n)
        fine_count=topk-coarse_count
        if fine_count>n:fine_count=n;coarse_count=topk-fine_count
        coarse_idx=score[:,n:].topk(coarse_count,dim=-1).indices+n
        fine_idx=score[:,:n].topk(fine_count,dim=-1).indices
        idx=torch.cat([coarse_idx,fine_idx],1)
        anchors=outputs_anchors_unact.gather(1,idx[...,None].expand(-1,-1,4))
        logits=outputs_logits.gather(1,idx[...,None].expand(-1,-1,outputs_logits.shape[-1])) if self.training else None
        content=memory.gather(1,idx[...,None].expand(-1,-1,memory.shape[-1]))
        return content,logits,anchors

    def _proposal_inputs(self,memory,spatial_shapes):
        if self.training or self.eval_spatial_size is None:
            anchors,valid=self._generate_anchors(spatial_shapes,device=memory.device)
        else:anchors,valid=self.anchors,self.valid_mask
        batch,total,_=memory.shape;n=self._fine_tokens
        scores=self.fine_heatmap.flatten(1).masked_fill(~valid[:,:n,0],float('-inf'))
        count=min(self.fine_candidate_topk,n)
        fine_idx=scores.topk(count,dim=-1).indices
        coarse_idx=torch.arange(n,total,device=memory.device)[None].expand(batch,-1)
        idx=torch.cat([fine_idx,coarse_idx],dim=1)
        masked=memory*valid.to(memory.dtype)
        proposed=masked.gather(1,idx[...,None].expand(-1,-1,memory.shape[-1]))
        anchors=anchors.expand(batch,-1,-1).gather(1,idx[...,None].expand(-1,-1,4))
        self._last_shortlist_indices=fine_idx
        return proposed,anchors,count

    def _get_decoder_input(self,memory,spatial_shapes,denoising_logits=None,denoising_bbox_unact=None):
        proposed,anchors,count=self._proposal_inputs(memory,spatial_shapes)
        # The original full-rank COCO projection runs only on shortlisted cells.
        output_memory=self.enc_output(proposed)
        logits=self.enc_score_head(output_memory)
        content,scores,top_anchors=self._select_topk(output_memory,logits,anchors,self.num_queries,fine_tokens=count)
        boxes=self.enc_bbox_head(content)+top_anchors
        bbox_list=[boxes.sigmoid()] if self.training else []
        score_list=[scores] if self.training else []
        content=self.tgt_embed.weight.unsqueeze(0).tile([memory.shape[0],1,1]) if self.learn_query_content else content.detach()
        boxes=boxes.detach()
        if denoising_bbox_unact is not None:
            boxes=torch.cat([denoising_bbox_unact,boxes],dim=1)
            content=torch.cat([denoising_logits,content],dim=1)
        return content,boxes,bbox_list,score_list

    def forward(self,feats,targets=None):
        try:
            outputs=super().forward(feats,targets)
            if self.training:outputs['fine_objectness_logits']=self.fine_heatmap
            return outputs
        finally:
            # Keep forward graphs in outputs only; allow EMA/deploy deepcopy.
            self.fine_heatmap=None
