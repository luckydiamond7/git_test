import torch
from torch import nn
from torch.nn import functional as F


class GatedBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.expand = nn.Conv2d(channels, channels * 2, 1)
        self.depthwise = nn.Conv2d(channels * 2, channels * 2, 3,
                                   padding=1, groups=channels * 2)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                       nn.Conv2d(channels, channels, 1))
        self.project = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        a, b = self.depthwise(self.expand(self.norm(x))).chunk(2, 1)
        y = a * b
        return x + self.scale * self.project(y * self.attention(y))


def region_pool(values, labels, count):
    b, c, h, w = values.shape
    index = labels.reshape(b, 1, h * w).expand(-1, c, -1)
    sums = values.new_zeros(b, c, count).scatter_add(2, index, values.flatten(2))
    sizes = values.new_zeros(b, 1, count).scatter_add(
        2, index[:, :1], values.new_ones(b, 1, h * w))
    return sums / sizes.clamp_min(1)


class SAMRegionEnhanceNet(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.width = width
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.enc1 = GatedBlock(width)
        self.down1 = nn.Conv2d(width, width * 2, 2, stride=2)
        self.enc2 = nn.Sequential(*[GatedBlock(width * 2) for _ in range(2)])
        self.down2 = nn.Conv2d(width * 2, width * 4, 2, stride=2)
        self.body = nn.Sequential(*[GatedBlock(width * 4) for _ in range(4)])
        self.up2 = nn.Conv2d(width * 4, width * 2, 1)
        self.dec2 = nn.Sequential(*[GatedBlock(width * 2) for _ in range(2)])
        self.up1 = nn.Conv2d(width * 2, width, 1)
        self.dec1 = GatedBlock(width)
        # Shared MLP operates on region descriptors, not on every pixel.
        self.region_mlp = nn.Sequential(nn.Conv1d(width + 6, 64, 1), nn.SiLU(),
                                        nn.Conv1d(64, 2 * width + 6, 1))
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.region_mlp[-1].weight)
        nn.init.zeros_(self.region_mlp[-1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def model_config(self):
        return {"width": self.width, "type": "SAMRegionEnhanceNet"}

    def forward(self, image, labels):
        """RGB [B,3,H,W], disjoint integer labels [B,H,W]; 0=background."""
        if labels.shape != (image.shape[0], *image.shape[-2:]):
            raise ValueError('RGB and mask shapes do not match')
        original_size = image.shape[-2:]
        ph, pw = (-original_size[0]) % 4, (-original_size[1]) % 4
        x = F.pad(image, (0, pw, 0, ph), mode='replicate')
        a = self.enc1(self.stem(x))
        b = self.enc2(self.down1(a))
        c = self.body(self.down2(b))
        b = self.dec2(b + F.interpolate(self.up2(c), size=b.shape[-2:], mode='bilinear', align_corners=False))
        f = self.dec1(a + F.interpolate(self.up1(b), size=a.shape[-2:], mode='bilinear', align_corners=False))
        f = f[..., :original_size[0], :original_size[1]]
        count = int(labels.max().item()) + 1
        mean = region_pool(image, labels, count)
        std = (region_pool(image.square(), labels, count) - mean.square()).clamp_min(0).add(1e-6).sqrt()
        descriptor = torch.cat((region_pool(f, labels, count), mean, std), 1)
        coefficients = self.region_mlp(descriptor).tanh()
        pixel = coefficients.gather(2, labels.flatten(1).unsqueeze(1).expand(-1, coefficients.shape[1], -1))
        pixel = pixel.reshape(image.shape[0], -1, *original_size)
        gamma, beta, gain, bias = torch.split(pixel, [self.width, self.width, 3, 3], 1)
        conditioned = f * (1 + 0.25 * gamma) + 0.25 * beta
        return image * (1 + 0.5 * gain) + 0.25 * bias + self.head(conditioned)

