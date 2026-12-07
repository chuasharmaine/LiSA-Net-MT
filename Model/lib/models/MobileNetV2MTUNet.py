"""MobileNetV2-encoder multi-task U-Net inspired by Rhanoui et al. (2025).

This is an independent PyTorch adaptation, not the authors' released code.
It shares MobileNetV2 features between a U-Net-style segmentation decoder and
a seven-class classification head. The paper does not specify every decoder
channel or layer, so those implementation choices are documented below.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2


class _DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class _Up(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = _DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class MobileNetV2MTUNet(nn.Module):
    """3-channel input, two-class mask logits, seven-class diagnosis logits.

    Decoder widths (128, 64, 32, 16, 16) are this study's implementation
    choices. No ImageNet weights are downloaded; this permits the same
    scratch-training protocol used for the other multi-task comparators.
    """

    def __init__(self, in_channels=3, seg_out_channels=2, cls_out_channels=7):
        super().__init__()
        if in_channels != 3:
            raise ValueError("MobileNetV2MTUNet requires three-channel images")
        self.encoder = mobilenet_v2(weights=None).features
        self.up16 = _Up(1280, 96, 128)
        self.up8 = _Up(128, 32, 64)
        self.up4 = _Up(64, 24, 32)
        self.up2 = _Up(32, 16, 16)
        self.up1 = _Up(16, 3, 16)
        self.seg_head = nn.Conv2d(16, seg_out_channels, 1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(1280, cls_out_channels),
        )

    def forward(self, x):
        original = x
        skips = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in (1, 3, 6, 13):
                skips.append(x)
        class_logits = self.cls_head(x)
        x = self.up16(x, skips[3])
        x = self.up8(x, skips[2])
        x = self.up4(x, skips[1])
        x = self.up2(x, skips[0])
        x = self.up1(x, original)
        return {"segmentation": self.seg_head(x), "classification": class_logits}
