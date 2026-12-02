import torch
from torch import nn

class SpatialScaleSelection(nn.Module):
    def __init__(self,channels=64,groups=4):
        super().__init__();self.groups=groups;self.channels=channels
        # Each group sees corresponding channels from every input scale.
        self.logits=nn.Conv2d(3*channels,3*groups,1,groups=groups)
        self.mix=nn.Conv2d(channels,channels,1,groups=groups,bias=False)
        self.gain=nn.Parameter(torch.zeros(1,channels,1,1))
        nn.init.zeros_(self.logits.weight);nn.init.zeros_(self.logits.bias)
    def forward(self,features):
        b,c,h,w=features[0].shape;g=self.groups
        stack=torch.stack([x.reshape(b,g,c//g,h,w) for x in features],dim=2)
        attention=self.logits(stack.reshape(b,3*c,h,w)).reshape(b,g,3,1,h,w).softmax(2)
        selected=(stack*attention).sum(2).reshape(b,c,h,w)
        return self.gain.tanh()*self.mix(selected)
