"""
model.py
========
Plain Conv2d version of the paper's ResNet generator/discriminator.
Rotational equivariance (the HEALPix RadialConv machinery) is dropped in
this first pass -- nn.Conv2d is already translation-equivariant on a flat
grid, which covers the main symmetry we care about here.

Generator and discriminator share the same architecture, differing only in
the number of output channels (n_bins for the generator, 1 for the
discriminator).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def act(x):
    """Shifted/rescaled leaky ReLU, matching the paper's activation."""
    return (F.leaky_relu(x, 0.2) - 0.3191) / 0.6466


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 1)
        with torch.no_grad():
            nn.init.normal_(self.conv1.weight)
            nn.init.zeros_(self.conv1.bias)
            nn.init.normal_(self.conv2.weight)
            nn.init.zeros_(self.conv2.bias)
        self.gamma = nn.Parameter(torch.tensor(1.))
        self.alpha = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        o = self.conv1(act(x * self.gamma))
        o = self.conv2(act(o)) * self.alpha + x
        return o


class ConvNet(nn.Module):
    """Shared architecture for generator (n_out=n_bins) and discriminator (n_out=1)."""
    def __init__(self, n_bins, n_out, channels=8, layers=4):
        super().__init__()
        self.init_conv = nn.Conv2d(n_bins, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(layers)])
        self.final_conv = nn.Conv2d(channels, n_out, 3, padding=1)
        self.alpha = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        x = self.init_conv(x)
        for b in self.blocks:
            x = b(x)
        x = self.final_conv(act(x * self.alpha))
        return x


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def ema_update(gen, gen_ema, alpha=0.999):
    """Exponential moving average of generator weights, used for
    generation/evaluation (more stable than the raw training weights)."""
    with torch.no_grad():
        for p, p_ema in zip(gen.parameters(), gen_ema.parameters()):
            p_ema.mul_(alpha).add_(p, alpha=1 - alpha)
