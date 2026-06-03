"""
Lightweight PyTorch N2V UNet.

Replicates the essential N2V architecture: a standard 2D UNet with the
blind-spot masking strategy applied to the loss. Used for both training
and inference benchmarks without requiring the TensorFlow n2v package.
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


class N2VUNet(nn.Module):
    """Standard UNet used as the N2V backbone. Output = 1-channel denoised image."""

    def __init__(self, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        in_ch = 1
        for f in features:
            self.downs.append(DoubleConv(in_ch, f))
            in_ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv(f * 2, f))

        self.head = nn.Conv2d(features[0], 1, 1)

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


def n2v_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE loss only at masked (blind-spot) pixel locations."""
    diff = (pred - target) ** 2
    return (diff * mask).sum() / (mask.sum() + 1e-8)


def make_n2v_batch(batch: torch.Tensor, mask_ratio: float = 0.02):
    """
    Apply N2V masking: replace a fraction of pixels with random neighbours,
    return (corrupted_input, original_target, mask).
    """
    B, C, H, W = batch.shape
    mask = torch.zeros_like(batch)
    corrupted = batch.clone()

    n_mask = max(1, int(H * W * mask_ratio))
    for b in range(B):
        ys = torch.randint(0, H, (n_mask,))
        xs = torch.randint(0, W, (n_mask,))
        # Replace with a random neighbour within ±5 pixels
        dy = torch.randint(-5, 6, (n_mask,)).clamp(0, H - 1)
        dx = torch.randint(-5, 6, (n_mask,)).clamp(0, W - 1)
        ny = (ys + dy).clamp(0, H - 1)
        nx = (xs + dx).clamp(0, W - 1)
        corrupted[b, :, ys, xs] = batch[b, :, ny, nx]
        mask[b, :, ys, xs] = 1.0

    return corrupted, batch, mask
