
import torch
from torch import nn

class LowRankPointwise(nn.Module):
    def __init__(self,in_channels,out_channels,rank):
        super().__init__()
        if not 0<rank<min(in_channels,out_channels):raise ValueError('Invalid rank')
        self.in_channels=in_channels;self.out_channels=out_channels;self.rank=rank
        self.reduce=nn.Conv2d(in_channels,rank,1,bias=False)
        self.expand=nn.Conv2d(rank,out_channels,1,bias=False)
    def forward(self,x):return self.expand(self.reduce(x))

@torch.no_grad()
def factorize(weight,bn_scale,rank):
    matrix=weight.flatten(1).float()
    scale=bn_scale.float().abs().clamp_min(1e-3)
    u,s,vh=torch.linalg.svd(matrix*scale[:,None],full_matrices=False)
    root=s[:rank].sqrt()
    left=(u[:,:rank]*root[None,:])/scale[:,None]
    right=root[:,None]*vh[:rank]
    energy=(s[:rank].square().sum()/s.square().sum().clamp_min(1e-20)).item()
    return right[:,:,None,None],left[:,:,None,None],energy
