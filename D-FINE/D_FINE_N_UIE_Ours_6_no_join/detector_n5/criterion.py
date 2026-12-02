import math
import torch
from torch.nn import functional as F
from src.core import register
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy,box_iou
from src.zoo.dfine.dfine_criterion import DFINECriterion

def shape_iou(box1, box2, xywh=True, scale=1, eps=1e-7,ratio=1.15):
    (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
    w1,h1,w2,h2=[v.clamp_min(eps) for v in (w1,h1,w2,h2)]
    w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
    b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
    b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
 
    # Intersection area
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    # Inner box IoU
    inner_b1_x1, inner_b1_x2, inner_b1_y1, inner_b1_y2 = x1 - w1_*ratio, x1 + w1_*ratio,\
                                                             y1 - h1_*ratio, y1 + h1_*ratio
    inner_b2_x1,inner_b2_x2, inner_b2_y1, inner_b2_y2 = x2 - w2_*ratio, x2 + w2_*ratio,\
                                                             y2 - h2_*ratio, y2 + h2_*ratio
    inner_inter = (torch.min(inner_b1_x2, inner_b2_x2) - torch.max(inner_b1_x1, inner_b2_x1)).clamp(0) * \
                   (torch.min(inner_b1_y2, inner_b2_y2) - torch.max(inner_b1_y1, inner_b2_y1)).clamp(0)
    inner_union = w1*ratio * h1*ratio + w2*ratio * h2*ratio - inner_inter + eps
    inner_iou = inner_inter/inner_union
    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps
    area_x1 = torch.min(b1_x1, b2_x1)
    area_y1 = torch.min(b1_y1, b2_y1)
    area_x2 = torch.max(b1_x2, b2_x2)
    area_y2 = torch.max(b1_y2, b2_y2)
    area= (area_x2 - area_x1) * (area_y2 - area_y1) + eps
    # IoU
    iou = inter / union
    g= ((area - union) / area)
    #Shape-Distance    #Shape-Distance    #Shape-Distance    #Shape-Distance    #Shape-Distance    #Shape-Distance    #Shape-Distance  
    ww = 2 * torch.pow(w2, scale) / (torch.pow(w2, scale) + torch.pow(h2, scale))
    hh = 2 * torch.pow(h2, scale) / (torch.pow(w2, scale) + torch.pow(h2, scale))
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)  # convex width
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)  # convex height
    c2 = cw ** 2 + ch ** 2 + eps                            # convex diagonal squared
    center_distance_x = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2) / 4
    center_distance_y = ((b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
    center_distance = hh * center_distance_x + ww * center_distance_y
    distance = center_distance / c2
    # aspect_ratio1 = w1/h1
    # aspect_ratio2 = w2/h2
    # ar_loss = 0.5*torch.abs(aspect_ratio1 - aspect_ratio2) / ((aspect_ratio1 + aspect_ratio2 + eps)/2)
    omiga_w = hh * torch.abs(w1 - w2) / torch.max(w1, w2)
    omiga_h = ww * torch.abs(h1 - h2) / torch.max(h1, h2)
    arctan = torch.atan(w2 / h2) - torch.atan(w1/ h1)
    v = (4.0 / math.pi ** 2) * (arctan ** 2)
    alpha = v / (1 - iou + v).clamp_min(eps)
    closs=alpha * v
    shape_cost = torch.pow(1 - torch.exp(-1 * omiga_w), 4) + torch.pow(1 - torch.exp(-1 * omiga_h), 4)
    # shape_cost = torch.pow(1 - torch.exp(-1 * ar_loss), 4)
    s=  0.5 * (shape_cost) + distance + closs
    return inner_iou,s,g  # IoU


def wasserstein_loss(pred, target, eps=1e-7, constant=12.8):
    """`Implementation of paper `Enhancing Geometric Factors into
    Model Learning and Inference for Object Detection and Instance
    Segmentation <https://arxiv.org/abs/2005.03572>`_.
    Code is modified from https://github.com/Zzh-tju/CIoU.
    Args:
        pred (Tensor): Predicted bboxes of format (x_center, y_center, w, h),
            shape (n, 4).
        target (Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).
    Return:
        Tensor: Loss tensor.
    """

    center1 = pred[:, :2]
    center2 = target[:, :2]

    whs = center1[:, :2] - center2[:, :2]

    center_distance = whs[:, 0] * whs[:, 0] + whs[:, 1] * whs[:, 1] + eps #

    w1 = pred[:, 2]  + eps
    h1 = pred[:, 3]  + eps
    w2 = target[:, 2] + eps
    h2 = target[:, 3] + eps

    wh_distance = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4

    wasserstein_2 = center_distance + wh_distance
    return torch.exp(-torch.sqrt(wasserstein_2) / constant)   

@register()
class Ours6NoJoin1N5Criterion(DFINECriterion):
    __share__=['num_classes']
    __inject__=['matcher']
    def __init__(self,matcher,weight_dict,losses,alpha=.75,gamma=2.,num_classes=4,
                 reg_max=32,boxes_weight_format=None,share_matched_indices=False,
                 outer_ratio=1.15,iou_ratio=.3,nwd_constant=12.8,hf_mix=.5,hf_warmup_epochs=10,fine_objectness_weight=.25,mal_warmup_epochs=10):
        super().__init__(matcher,weight_dict,losses,alpha,gamma,num_classes,reg_max,
                         boxes_weight_format,share_matched_indices)
        if not 0<=hf_mix<=1 or hf_warmup_epochs<0:raise ValueError('Invalid HF blend schedule')
        self.outer_ratio=outer_ratio;self.iou_ratio=iou_ratio;self.nwd_constant=nwd_constant
        self.fine_objectness_weight=fine_objectness_weight
        self.mal_warmup_epochs=mal_warmup_epochs;self._mal_factor=0.
        self.hf_mix=hf_mix;self.hf_warmup_epochs=hf_warmup_epochs;self._hf_factor=0.
    def loss_labels_vfl(self,outputs,targets,indices,num_boxes,values=None):
        # MAL adapted from official DEIMCriterion.loss_labels_mal, Apache-2.0.
        # Copyright (c) 2024 The DEIM Authors. Modified: FP32 and VFL warmup.
        base=super().loss_labels_vfl(outputs,targets,indices,num_boxes,values)
        idx=self._get_src_permutation_idx(indices)
        logits=outputs['pred_logits'].float()
        with torch.no_grad():
            if values is None:
                pred=outputs['pred_boxes'][idx].float()
                truth=torch.cat([t['boxes'][j] for t,(_,j) in zip(targets,indices)]).float()
                quality=box_iou(box_cxcywh_to_xyxy(pred),box_cxcywh_to_xyxy(truth))[0].diag().clamp(0,1)
            else:quality=values.float().clamp(0,1)
            labels=torch.cat([t['labels'][j] for t,(_,j) in zip(targets,indices)])
            positive=torch.zeros_like(logits)
            positive[idx[0],idx[1],labels]=1.
            score=torch.zeros_like(logits)
            score[idx[0],idx[1],labels]=quality.pow(self.gamma)
            weight=logits.sigmoid().pow(self.gamma)*(1-positive)+positive
        mal=F.binary_cross_entropy_with_logits(logits,score,weight=weight,reduction='sum')/num_boxes
        return {'loss_vfl':(1-self._mal_factor)*base['loss_vfl']+self._mal_factor*mal}
    def loss_boxes(self,outputs,targets,indices,num_boxes,boxes_weight=None):
        base=super().loss_boxes(outputs,targets,indices,num_boxes,boxes_weight)
        if self._hf_factor==0:return base
        idx=self._get_src_permutation_idx(indices);pred=outputs['pred_boxes'][idx].float()
        target=torch.cat([t['boxes'][j] for t,(_,j) in zip(targets,indices)],dim=0).float()
        nwd=1-wasserstein_loss(pred,target,constant=self.nwd_constant)
        iou,shape,_=shape_iou(pred,target,ratio=self.outer_ratio)
        hf=(1-self.iou_ratio)*nwd+self.iou_ratio*(1-iou.squeeze(-1)+shape.squeeze(-1))
        if boxes_weight is not None:hf=hf*boxes_weight
        hf=hf.sum()/num_boxes
        base['loss_giou']=(1-self._hf_factor)*base['loss_giou']+self._hf_factor*hf
        return base
    def forward(self,outputs,targets,**kwargs):
        epoch=float(kwargs.get('epoch',0))
        self._mal_factor=min(max(epoch/max(self.mal_warmup_epochs,1),0.),1.)
        ramp=min(max((epoch+1)/max(self.hf_warmup_epochs,1),0.),1.) if self.hf_warmup_epochs>0 else 1.
        self._hf_factor=self.hf_mix*ramp
        losses=super().forward(outputs,targets,**kwargs)
        if 'fine_objectness_logits' in outputs:
            losses['loss_fine_objectness']=self.fine_objectness_weight*fine_objectness_loss(outputs['fine_objectness_logits'],targets)
        return losses


def fine_objectness_loss(logits,targets):
    """Class-agnostic Gaussian center supervision from training boxes only."""
    logits=logits.float();batch,_,height,width=logits.shape
    with torch.no_grad():
        target=torch.zeros_like(logits)
        y=torch.arange(height,device=logits.device,dtype=torch.float32)[None,:,None]
        x=torch.arange(width,device=logits.device,dtype=torch.float32)[None,None,:]
        for i,item in enumerate(targets):
            boxes=item['boxes'].float()
            if not len(boxes):continue
            cx=(boxes[:,0]*width).floor().clamp(0,width-1)[:,None,None]
            cy=(boxes[:,1]*height).floor().clamp(0,height-1)[:,None,None]
            sx=(boxes[:,2]*width/6).clamp_min(1)[:,None,None]
            sy=(boxes[:,3]*height/6).clamp_min(1)[:,None,None]
            gaussian=torch.exp(-.5*(((x-cx)/sx).square()+((y-cy)/sy).square()))
            target[i,0]=gaussian.amax(dim=0)
    prob=logits.sigmoid().clamp(1e-4,1-1e-4)
    positive=(target==1).float();negative=(target<1).float()
    pos=-prob.log()*(1-prob).square()*positive
    neg=-(1-prob).log()*prob.square()*(1-target).pow(4)*negative
    return (pos.sum()+neg.sum())/positive.sum().clamp_min(1)
