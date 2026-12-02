from torch import nn
from .global_losses import CombinedLoss
from .sam_region_losses import RegionLoss

class SAMEnhancementLoss(nn.Module):
    def __init__(self, device, region_weight=.2, vgg_weight=1.):
        super().__init__()
        self.global_loss = CombinedLoss(device).eval()
        self.region_loss = RegionLoss()
        self.region_weight, self.vgg_weight = region_weight, vgg_weight
        self.effective_region_weight = region_weight / 10

    def train(self, mode=True):
        super().train(mode)
        self.global_loss.eval()
        return self

    def set_epoch(self, epoch):
        self.effective_region_weight = self.region_weight * min(1., (epoch + 1) / 10.)

    def forward(self, prediction, target, labels):
        _, mse, vgg, structural = self.global_loss(prediction, target)
        region, rmse, rssim = self.region_loss(prediction, target, labels)
        total = mse + structural + self.vgg_weight * vgg + self.effective_region_weight * region
        return total, mse, vgg, structural, rmse, rssim

