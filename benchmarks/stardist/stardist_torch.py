"""
PyTorch StarDist-equivalent model (no TensorFlow dependency).

Architecture: shared UNet encoder → two heads:
  - prob_head: P(object center) per pixel
  - dist_head: 32 star-convex polygon distances per pixel

This replicates the StarDist2D architecture and is used for both
training and inference benchmarks on x86 and aarch64 alike.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class StarDistTorch(nn.Module):
    """
    Input:  (B, 1, H, W)  – single-channel fluorescence image
    Outputs:
      prob  (B, 1, H, W)  – object probability logit
      dist  (B, 32, H, W) – star-convex polygon distances (32 rays)
    """

    N_RAYS = 32

    def __init__(self, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups   = nn.ModuleList()
        self.pool  = nn.MaxPool2d(2, 2)

        in_ch = 1
        for f in features:
            self.downs.append(DoubleConv(in_ch, f))
            in_ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv(f * 2, f))

        self.prob_head = nn.Conv2d(features[0], 1, 1)
        self.dist_head = nn.Sequential(
            nn.Conv2d(features[0], self.N_RAYS, 1),
            nn.Softplus(),  # distances must be > 0
        )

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

        return self.prob_head(x), self.dist_head(x)


def stardist_loss(prob_pred, dist_pred, prob_target, dist_target, mask):
    """Combined BCE (prob) + masked MSE (dist) loss."""
    prob_loss = F.binary_cross_entropy_with_logits(prob_pred, prob_target)
    dist_mse  = ((dist_pred - dist_target) ** 2 * mask).sum() / (mask.sum() + 1e-8)
    return prob_loss + dist_mse
