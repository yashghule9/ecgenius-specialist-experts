"""1D ResUNet for per-lead P/QRS/T segmentation -- the learned half of T6.

Takes all 12 leads at once (one encoder trunk sees all of them together, so a
wave that's ambiguous on one lead can still be disambiguated using the
others) but predicts a *separate* 4-class mask per lead, because LUDB's
expert annotations are themselves per-lead (the same instant can be, say,
inside the T wave on lead II but already background on V1).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ecgenius.measure.mask_codec import N_CLASSES


class ResBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ResUNet1D(nn.Module):
    """12-lead ECG in, (12, 4, L) per-lead class logits out.

    `base_channels` sized for CPU/small-GPU training on LUDB's ~140 training
    records, not for a production-scale run -- see docs/05_5G_explainer.pdf
    Section 5 for where this sits in the bigger pipeline.
    """

    def __init__(self, n_leads: int = 12, base_channels: int = 16, n_stages: int = 3):
        super().__init__()
        self.n_leads = n_leads
        self.n_stages = n_stages

        enc_channels = [n_leads] + [base_channels * (2**i) for i in range(n_stages)]
        self.encoders = nn.ModuleList(
            [ResBlock1D(enc_channels[i], enc_channels[i + 1]) for i in range(n_stages)]
        )
        self.pool = nn.MaxPool1d(2)

        bottleneck_channels = enc_channels[-1] * 2
        self.bottleneck = ResBlock1D(enc_channels[-1], bottleneck_channels)

        dec_channels = [bottleneck_channels] + enc_channels[1:][::-1]
        self.decoders = nn.ModuleList(
            [
                ResBlock1D(dec_channels[i] + enc_channels[n_stages - i], dec_channels[i + 1])
                for i in range(n_stages)
            ]
        )

        self.head = nn.Conv1d(dec_channels[-1], n_leads * N_CLASSES, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_leads, L) -> logits: (B, n_leads, N_CLASSES, L)."""
        skips = []
        h = x
        for encoder in self.encoders:
            h = encoder(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = decoder(h)

        h = F.interpolate(h, size=x.shape[-1], mode="linear", align_corners=False)
        logits = self.head(h)  # (B, n_leads * N_CLASSES, L)
        batch_size, _, length = logits.shape
        return logits.view(batch_size, self.n_leads, N_CLASSES, length)
