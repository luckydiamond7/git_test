"""Equal-per-region losses. Mask-normalized SSIM excludes foreign pixels."""
import torch
from torch import nn
from torch.nn import functional as F


def masked_ssim_loss(prediction, target, mask):
    # Gaussian local moments over ONLY pixels belonging to this region.
    axis = torch.arange(11, device=prediction.device, dtype=prediction.dtype) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    window = (kernel[:, None] * kernel[None, :])[None, None]
    support = F.conv2d(mask, window, padding=5).clamp_min(1e-8)
    def moment(value):
        return F.conv2d(value * mask, window.expand(3, 1, 11, 11), padding=5, groups=3) / support
    mx, my = moment(prediction), moment(target)
    vx = (moment(prediction.square()) - mx.square()).clamp_min(0)
    vy = (moment(target.square()) - my.square()).clamp_min(0)
    cov = moment(prediction * target) - mx * my
    score = ((2 * mx * my + .01 ** 2) * (2 * cov + .03 ** 2)) / ((mx.square() + my.square() + .01 ** 2) * (vx + vy + .03 ** 2))
    return 1 - (score * mask).sum((1, 2, 3)) / (3 * mask.sum((1, 2, 3))).clamp_min(1)


class RegionLoss(nn.Module):
    def forward(self, prediction, target, labels):
        image_losses = []
        image_mse, image_ssim = [], []
        for batch in range(prediction.shape[0]):
            ids = labels[batch].unique()
            ids = ids[ids > 0]  # uncovered background is supervised by global loss
            if ids.numel() == 0:
                raise ValueError('No SAM region survives resizing')
            mses, ssims = [], []
            for group in ids.split(8):
                mask = (labels[batch][None, None] == group[:, None, None, None]).to(prediction.dtype)
                p = prediction[batch:batch + 1].expand(len(group), -1, -1, -1)
                t = target[batch:batch + 1].expand_as(p)
                mses.append(((p - t).square() * mask).sum((1, 2, 3)) / (3 * mask.sum((1, 2, 3))))
                ssims.append(masked_ssim_loss(p, t, mask))
            mse, structural = torch.cat(mses).mean(), torch.cat(ssims).mean()
            image_mse.append(mse)
            image_ssim.append(structural)
            image_losses.append(mse + structural)
        return torch.stack(image_losses).mean(), torch.stack(image_mse).mean(), torch.stack(image_ssim).mean()

