"""BiTemporal Seismic U-Net.

A Siamese, dual-stream U-Net for bi-temporal flood-water segmentation from
Sentinel-1 SAR imagery (Sen1Floods11). The encoder blocks are built from
multi-dilation residual convolutions, the design pattern used by several
seismic image segmentation networks (fault / facies detection) to pick up
thin, low-contrast linear structures buried in speckle-like noise -- a
problem shape shared with flood-edge detection in SAR. See README.md for
the full list of references this design draws on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    """Channel-attention gate (Hu et al., 2018 - Squeeze-and-Excitation Networks)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class SeismicResDilatedBlock(nn.Module):
    """Multi-dilation residual block.

    Three parallel 3x3 convolutions at dilation rates (1, 2, 4) are fused by
    a 1x1 convolution and added to a projected residual path, followed by a
    plain 3x3 refinement convolution. This "atrous pyramid + residual"
    pattern is used by seismic fault/facies U-Nets (Wu et al., 2019,
    FaultSeg3D; Alaudah et al., 2019; Gao et al., 2022, "Fault Imaging of
    Seismic Data Based on a Modified U-Net with Dilated Convolution") to
    recover thin, multi-scale linear structures from noisy volumetric data.
    """

    def __init__(self, in_channels: int, out_channels: int, dilations=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=d,
                        dilation=d,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                )
                for d in dilations
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * len(dilations), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.residual = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)
        self.se = SqueezeExcite(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_out = torch.cat([b(x) for b in self.branches], dim=1)
        fused = self.act(self.fuse(branch_out))
        fused = self.refine(fused)
        out = self.act(fused + self.residual(x))
        return self.se(out)


class Down(nn.Module):
    """Learned (strided-conv) downsampling followed by a residual-dilated block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.block = SeismicResDilatedBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.pool(x))


class TemporalFusion(nn.Module):
    """Fuses same-scale encoder features from the t0 and t1 branches.

    Combines concatenation and absolute difference (Daudt et al., 2018,
    "Fully Convolutional Siamese Networks for Change Detection" -- the
    FC-Siam-conc / FC-Siam-diff strategies) and lets a squeeze-excitation
    gate learn which channels carry genuine temporal change versus shared,
    unchanged content.
    """

    def __init__(self, channels: int, out_channels: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.se = SqueezeExcite(out_channels)

    def forward(self, feat_t0: torch.Tensor, feat_t1: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(feat_t0 - feat_t1)
        fused = torch.cat([feat_t0, feat_t1, diff], dim=1)
        return self.se(self.project(fused))


class Up(nn.Module):
    """Transpose-conv upsampling, skip-fusion concatenation, residual-dilated block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.block = SeismicResDilatedBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upconv(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class SiameseStem(nn.Module):
    """Per-modality input projection so t0/t1 can have different channel counts.

    The two temporal inputs are not always the same sensor/product (e.g. a
    single-band JRC permanent-water layer as the pre-flood reference versus
    a two-band Sentinel-1 VV/VH post-flood scene), so each branch gets its
    own stem convolution that lifts it to a shared width before the
    (weight-shared) Siamese body takes over.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class BiTemporalSeismicUNet(nn.Module):
    """Dual-input (t0, t1) Siamese U-Net for bi-temporal flood segmentation.

    Parameters
    ----------
    t0_channels, t1_channels:
        Number of input bands for the pre-flood and post-flood/event
        rasters respectively. They may differ (see `SiameseStem`).
    num_classes:
        Number of output logit channels (1 for binary flood/not-flood).
    base_channels:
        Width of the first encoder stage; doubled at every downsampling.
    depth:
        Number of downsampling stages (encoder blocks below the stem).
    """

    def __init__(
        self,
        t0_channels: int = 1,
        t1_channels: int = 2,
        num_classes: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        self.depth = depth
        widths = [base_channels * (2**i) for i in range(depth + 1)]

        self.stem_t0 = SiameseStem(t0_channels, widths[0])
        self.stem_t1 = SiameseStem(t1_channels, widths[0])
        self.stem_block = SeismicResDilatedBlock(widths[0], widths[0])

        # Weight-shared Siamese encoder body (applied independently to each branch).
        self.downs = nn.ModuleList(
            [Down(widths[i], widths[i + 1]) for i in range(depth)]
        )

        # One temporal-fusion module per scale (including the stem scale).
        self.fusions = nn.ModuleList([TemporalFusion(w, w) for w in widths])

        self.ups = nn.ModuleList(
            [
                Up(widths[i + 1], widths[i], widths[i])
                for i in reversed(range(depth))
            ]
        )

        self.head = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    def _encode(self, x: torch.Tensor, stem: nn.Module) -> list[torch.Tensor]:
        feats = [stem(x)]
        feats[0] = self.stem_block(feats[0])
        cur = feats[0]
        for down in self.downs:
            cur = down(cur)
            feats.append(cur)
        return feats

    def forward(self, t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
        feats_t0 = self._encode(t0, self.stem_t0)
        feats_t1 = self._encode(t1, self.stem_t1)

        fused = [
            fusion(f0, f1) for fusion, f0, f1 in zip(self.fusions, feats_t0, feats_t1)
        ]

        x = fused[-1]
        for i, up in enumerate(self.ups):
            skip = fused[self.depth - 1 - i]
            x = up(x, skip)

        return self.head(x)
