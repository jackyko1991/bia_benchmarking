"""Lightweight 3D UNet mimicking PlantSeg's boundary prediction network."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class PlantSegUNet3D(nn.Module):
    """
    3D UNet for volumetric boundary/instance segmentation.
    Input:  (B, 1, D, H, W)
    Output: (B, 2, D, H, W)  – background / boundary logits
    """

    def __init__(self, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool3d(2, 2)

        in_ch = 1
        for f in features:
            self.downs.append(DoubleConv3D(in_ch, f))
            in_ch = f

        self.bottleneck = DoubleConv3D(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose3d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv3D(f * 2, f))

        self.head = nn.Conv3d(features[0], 2, 1)

    def forward(self, x):
        skip = []
        for down in self.downs:
            x = down(x)
            skip.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            s = skip[-(i // 2 + 1)]
            if x.shape != s.shape:
                x = F.interpolate(x, size=s.shape[2:])
            x = torch.cat([s, x], dim=1)
            x = self.ups[i + 1](x)

        return self.head(x)
