"""VGG16-encoder U-Net with a swappable bottleneck.

The three ablation variants differ *only* in the bottleneck:
  quantum   — 4-qubit variational circuit
  classical — dense layer of identical output width (the control)
  none      — no bottleneck path at all; decoder sees skips only
Everything else is held fixed, which is what makes the comparison meaningful.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16

from .config import Config
from .quantum import build_bottleneck

# torchvision's vgg16.features already contains the MaxPool layers (at indices
# 4, 9, 16, 23, 30). We slice the conv runs BETWEEN them and apply pooling
# ourselves, so we can tap the pre-pool activations as U-Net skip tensors.
_BLOCK_SPANS = [(0, 4), (5, 9), (10, 16), (17, 23), (24, 30)]
_BLOCK_CH = [64, 128, 256, 512, 512]


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class VGG16UNet(nn.Module):
    def __init__(self, cfg: Config, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.train.variant

        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg16(weights=weights).features
        self.blocks = nn.ModuleList([features[a:b] for a, b in _BLOCK_SPANS])
        self.pool = nn.MaxPool2d(2, 2)

        if cfg.train.freeze_encoder:
            for p in self.blocks.parameters():
                p.requires_grad_(False)

        n_q = cfg.quantum.n_qubits
        self.bottleneck = build_bottleneck(self.variant, cfg.quantum)
        # Encoder trunk (512-d after global average pooling) -> n_qubits features.
        # A learned projection, rather than "take the first 4", because taking
        # the first 4 of 512 by position is arbitrary and indefensible.
        self.to_bottleneck = nn.Linear(_BLOCK_CH[-1], n_q) if self.bottleneck else None
        # Project the bottleneck output back to a channel bias for the decoder.
        self.from_bottleneck = nn.Linear(n_q, 64) if self.bottleneck else None

        # 8x8x512 -> 16 -> 32 -> 64 -> 128, concatenating the matching skip each time
        up_in = [512, 256, 128, 64]
        skip_ch = [512, 256, 128, 64]
        dec_out = [256, 128, 64, 64]
        self.ups = nn.ModuleList(
            [nn.ConvTranspose2d(up_in[i], up_in[i], 2, stride=2) for i in range(4)]
        )
        self.decs = nn.ModuleList(
            [_conv_block(up_in[i] + skip_ch[i], dec_out[i]) for i in range(4)]
        )
        extra = 64 if self.bottleneck else 0
        self.head = nn.Conv2d(dec_out[-1] + extra, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i < 4:
                skips.append(x)      # 128^2x64, 64^2x128, 32^2x256, 16^2x512
                x = self.pool(x)
        # x is now (B, 512, 8, 8) for a 128x128 input

        bias = None
        if self.bottleneck is not None:
            g = torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1)      # (B,512)
            z = self.bottleneck(self.to_bottleneck(g))                         # (B,n_q)
            bias = self.from_bottleneck(z)                                     # (B,64)

        y = x                                       # (B, 512, 8, 8)
        for i in range(4):
            y = self.ups[i](y)
            y = torch.cat([y, skips[3 - i]], dim=1)
            y = self.decs[i](y)

        if bias is not None:
            # Spatially uniform, content-dependent bias field — this is exactly
            # what a scalar bottleneck can contribute, and no more.
            b = bias[:, :, None, None].expand(-1, -1, y.shape[2], y.shape[3])
            y = torch.cat([y, b], dim=1)
        return self.head(y)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
