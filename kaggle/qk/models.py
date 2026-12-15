"""VGG16-encoder U-Net with a swappable bottleneck: src/qtl/models.py (the corrected implementation behind the
submitted Tables IV-V) plus two switches that re-introduce the audited defects one at a time:

  skips=False        defect A3: the decoder receives no encoder feature maps (plain encoder-decoder)
  q_trainable=False  defect A2: the circuit's entangler weights are a fixed random draw that never trains
  (defect A1, the slice-level split, lives in qk.data.make_split)

Bottleneck path (unchanged): GAP(512) -> Linear(512 -> n) -> bottleneck(n -> n) -> Linear(n -> 64) -> broadcast to
a spatially uniform 64-channel map, concatenated in front of the 1x1 output head.
"""
from __future__ import annotations

import torch
from torch import nn

from .quantum import build_bottleneck

_BLOCK_SPANS = [(0, 4), (5, 9), (10, 16), (17, 23), (24, 30)]
_BLOCK_CH = [64, 128, 256, 512, 512]


def _conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class VGG16UNet(nn.Module):
    def __init__(self, variant="quantum", n_qubits=4, n_layers=2, q_trainable=True, skips=True,
                 freeze_encoder=True, pretrained=True, seed=0):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.blocks = nn.ModuleList([features[a:b] for a, b in _BLOCK_SPANS])
        self.pool = nn.MaxPool2d(2, 2)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.blocks.parameters():
                p.requires_grad_(False)
        self.skips = skips
        self.bottleneck = build_bottleneck(variant, n_qubits, n_layers, q_trainable, seed)
        self.to_bottleneck = nn.Linear(_BLOCK_CH[-1], n_qubits) if self.bottleneck is not None else None
        self.from_bottleneck = nn.Linear(n_qubits, 64) if self.bottleneck is not None else None
        up_in, skip_ch, dec_out = [512, 256, 128, 64], [512, 256, 128, 64], [256, 128, 64, 64]
        self.ups = nn.ModuleList([nn.ConvTranspose2d(up_in[i], up_in[i], 2, stride=2) for i in range(4)])
        self.decs = nn.ModuleList([_conv_block(up_in[i] + (skip_ch[i] if skips else 0), dec_out[i]) for i in range(4)])
        self.head = nn.Conv2d(dec_out[-1] + (64 if self.bottleneck is not None else 0), 1, kernel_size=1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i < 4:
                skips.append(x)
                x = self.pool(x)
        bias = None
        if self.bottleneck is not None:
            g = torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1)
            z = self.bottleneck(self.to_bottleneck(g).float())
            bias = self.from_bottleneck(z.to(g.dtype) if g.dtype != torch.float32 else z)
        y = x
        for i in range(4):
            y = self.ups[i](y)
            if self.skips:
                y = torch.cat([y, skips[3 - i]], dim=1)
            y = self.decs[i](y)
        if bias is not None:
            b = bias.to(y.dtype)[:, :, None, None].expand(-1, -1, y.shape[2], y.shape[3])
            y = torch.cat([y, b], dim=1)
        return self.head(y)

    def bottleneck_features(self, x):
        """(GAP 512-d, bottleneck input n-d, bottleneck output n-d) for analysis."""
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i < 4:
                x = self.pool(x)
        g = torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1)
        if self.bottleneck is None:
            return g, None, None
        a = self.to_bottleneck(g).float()
        return g, a, self.bottleneck(a)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.blocks.eval()            # VGG has no BN/dropout in .features, but keep the frozen part in eval anyway
        return self

    def compact_state(self):
        """state_dict without the frozen ImageNet encoder (re-created from torchvision on load): ~22 MB not ~80 MB."""
        sd = self.state_dict()
        if self.freeze_encoder:
            sd = {k: v for k, v in sd.items() if not k.startswith("blocks.")}
        return sd

    def load_compact(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not (self.freeze_encoder and k.startswith("blocks."))]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]} unexpected {list(unexpected)[:5]}")


def n_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def bottleneck_params(model):
    mods = [m for m in (model.to_bottleneck, model.bottleneck, model.from_bottleneck) if m is not None]
    return sum(p.numel() for m in mods for p in m.parameters() if p.requires_grad)
