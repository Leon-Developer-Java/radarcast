"""
Radar Decoder with spatial upsampling (mirrors RadarEncoder).

Architecture (default: in_ch=128, out_ch=4):
    Input     (B, 128, Z=30, H=32,  W=32 )   ← from encoder latent
    VerticalConv + Fusion3D  (3D decoding, symmetric to encoder)
    Stage 3   UpBlock2D  128 → 64    H/4 → H/2  (32  → 64)
    Stage 2   UpBlock2D   64 → 32    H/2 → H    (64  → 128)
    Stage 1   ResBlock2D  32 → 32
              Conv2d(32 → 4, 1×1) + Sigmoid
    Output    (B,   4, Z=30, H=128, W=128)
"""

import torch
import torch.nn as nn
from .encoder import ResBlock2D, VerticalConv, Fusion3D


class UpBlock2D(nn.Module):
    """
    2× bilinear upsample → Conv2d → GroupNorm → GELU → ResBlock2D.

    Bilinear upsample is preferred over ConvTranspose2d to avoid
    checkerboard artefacts common in transposed convolution outputs.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )
        self.res = ResBlock2D(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.up(x))


class RadarDecoder(nn.Module):
    """
    3D Radar Decoder.

    Reconstructs the original radar volume from the encoder latent by:
      - VerticalConv + Fusion3D (3D latent processing, mirrors encoder)
      - 2D UpBlocks per Z-level (symmetric spatial upsampling)
      - Sigmoid output to ensure values are in [0, 1] (normalised ZH)

    Args:
        in_ch  (int): latent channels (must equal encoder.latent_ch = base_dim×4)
        out_ch (int): output radar channels (default 4)

    Input / Output:
        Input  → (B, in_ch, Z,   H//4, W//4)
        Output → (B, out_ch, Z,  H,    W   )
    """

    def __init__(self, in_ch: int = 128, out_ch: int = 4):
        super().__init__()

        # 3D processing (mirrors encoder's vertical + fusion)
        self.vertical = VerticalConv(in_ch)
        self.fusion   = Fusion3D(in_ch)

        # 2D upsampling stages
        self.stage3 = UpBlock2D(in_ch,      in_ch // 2)   # 128 → 64,  H/4 → H/2
        self.stage2 = UpBlock2D(in_ch // 2, in_ch // 4)   # 64  → 32,  H/2 → H

        # Output head
        self.out = nn.Sequential(
            ResBlock2D(in_ch // 4, in_ch // 4),
            nn.Conv2d(in_ch // 4, out_ch, 1),
            nn.Sigmoid(),   # normalised output in [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, in_ch, Z, H//4, W//4)
        Returns:
            recon: (B, out_ch, Z, H, W)
        """
        B, C, Z, H, W = z.shape

        # 3D decoding
        zv  = self.vertical(z)
        z3d = self.fusion(z + zv)

        # 2D upsampling — flatten Z into batch dimension
        x = z3d.permute(0, 2, 1, 3, 4).reshape(B * Z, C, H, W)
        x = self.stage3(x)   # (B*Z, 64,    H*2, W*2)
        x = self.stage2(x)   # (B*Z, 32,    H*4, W*4)
        x = self.out(x)      # (B*Z, out_ch, H*4, W*4)

        _, Co, Ho, Wo = x.shape
        return x.view(B, Z, Co, Ho, Wo).permute(0, 2, 1, 3, 4)   # (B, out_ch, Z, H*4, W*4)
