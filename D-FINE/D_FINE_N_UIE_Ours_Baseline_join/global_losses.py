"""MSE + VGG + SSIM loss used by lite_uie_dfine_v2 pretraining."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


def _fspecial_gauss_1d(size, sigma):
    coordinates = torch.arange(size, dtype=torch.float)
    coordinates -= size // 2
    window = torch.exp(-(coordinates ** 2) / (2 * sigma ** 2))
    window /= window.sum()
    return window.unsqueeze(0).unsqueeze(0)


def _gaussian_filter(image, window):
    channels = image.shape[1]
    output = F.conv2d(image, window, stride=1, padding=0, groups=channels)
    return F.conv2d(output, window.transpose(2, 3), stride=1, padding=0, groups=channels)


def ssim(first, second, win_size=11, win_sigma=10, data_range=1, size_average=True):
    if first.ndim != 4 or first.shape != second.shape or first.dtype != second.dtype:
        raise ValueError("SSIM inputs must be same-shaped four-dimensional tensors with the same dtype")
    if win_size % 2 != 1:
        raise ValueError("SSIM window size must be odd")
    window = _fspecial_gauss_1d(win_size, win_sigma)
    window = window.repeat(first.shape[1], 1, 1, 1).to(first.device, dtype=first.dtype)

    mean_first = _gaussian_filter(first, window)
    mean_second = _gaussian_filter(second, window)
    mean_first_sq = mean_first.square()
    mean_second_sq = mean_second.square()
    mean_product = mean_first * mean_second
    variance_first = _gaussian_filter(first * first, window) - mean_first_sq
    variance_second = _gaussian_filter(second * second, window) - mean_second_sq
    covariance = _gaussian_filter(first * second, window) - mean_product
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    contrast = (2 * covariance + c2) / (variance_first + variance_second + c2)
    value = ((2 * mean_product + c1) / (mean_first_sq + mean_second_sq + c1)) * contrast
    value = value.mean(dim=(-1, -2, -3))
    return value.mean() if size_average else value


class VGGLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        try:
            vgg = models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1)
        except AttributeError:
            vgg = models.vgg19_bn(pretrained=True)
        # Keep the original V2 module mode unchanged for training compatibility.
        self.features = nn.Sequential(*list(vgg.children())[0][:-3]).to(device)
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, image):
        return self.features(image)


class CombinedLoss(nn.Module):
    """Exact V2 objective: MSE + VGG feature L1 + (1 - SSIM)."""

    def __init__(self, device):
        super().__init__()
        self.vgg_loss = VGGLoss(device)
        self.mse_loss = nn.MSELoss().to(device)
        self.l1_loss = nn.L1Loss().to(device)
        print("VGG model is loaded")

    def forward(self, output, target):
        output_features = self.vgg_loss(output)
        target_features = self.vgg_loss(target)
        mse_value = self.mse_loss(output, target)
        ssim_value = 1.0 - ssim(output, target)
        vgg_value = self.l1_loss(output_features, target_features)
        total = mse_value + vgg_value + ssim_value
        return total, mse_value, vgg_value, ssim_value

