"""
Radar Encoder with spatial downsampling.

Architecture (default: in_channels=4, base_dim=32):
    Input     (B,   4, Z=30, H=128, W=128)
    Stage 1   DownBlock2D  4  → 32    H → H/2   (128 → 64)
    Stage 2   DownBlock2D  32 → 64    H → H/4   (64  → 32)
    Stage 3   ResBlock2D   64 → 128
    VerticalConv  — models vertical echo structure along Z axis
    Fusion3D      — re-couples horizontal (H,W) and vertical (Z) features
    Output    (B, 128, Z=30, H=32,  W=32 )   ← latent representation
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────
#  Shared building blocks
# ─────────────────────────────────────────────────────────────────────

class ResBlock2D(nn.Module):
    """
    2D residual block — processes each Z-level independently.
    Pre-activation order: Conv → GroupNorm → GELU → Conv → GroupNorm.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1   = nn.GroupNorm(8, out_ch)
        self.act   = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2   = nn.GroupNorm(8, out_ch)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.skip(x))


class DownBlock2D(nn.Module):
    """
    ResBlock2D followed by learnable stride-2 downsampling.
    kernel=3, stride=2, pad=1 → exact halving for even spatial sizes.
    Preferred over MaxPool: preserves learned features rather than discarding.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.res  = ResBlock2D(in_ch, out_ch)
        self.down = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.res(x))


class VerticalConv(nn.Module):
    """
    Per-(H,W) Conv1D along the Z axis with residual connection.

    Physical motivation: models vertical echo structure such as storm-top
    height, bright band, and ZDR column — features that require aggregating
    information across height levels at the same horizontal location.

    Implementation: reshapes (B,C,Z,H,W) → (B*H*W, C, Z), applies 1D conv,
    then reshapes back. Residual + GroupNorm for stable training.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1),
        )
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, Z, H, W)"""
        B, C, Z, H, W = x.shape
        h = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, C, Z)
        h = self.conv(h)
        h = h.view(B, H, W, C, Z).permute(0, 3, 4, 1, 2)   # → (B, C, Z, H, W)
        return self.norm(x + h)                               # residual + norm


class Fusion3D(nn.Module):
    """
    Full 3×3×3 convolution to re-couple horizontal (H,W) and vertical (Z) features.

    After DownBlock2D (horizontal) and VerticalConv (vertical) process features
    separately, Fusion3D captures cross-dimensional interactions — e.g., the
    correlation between a reflectivity cell at ground level and its echo aloft.
    This cannot be captured by 2D or 1D convolutions alone.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────────
#  Encoder
# ─────────────────────────────────────────────────────────────────────

class RadarEncoder(nn.Module):
    """
    3D Radar Encoder.

    Encodes a multi-channel 3D radar volume into a spatially compressed
    latent representation using a combination of:
      - 2D ResBlocks (per Z-level spatial feature extraction)
      - Learnable stride-2 downsampling (4× spatial compression)
      - VerticalConv (vertical echo structure modeling)
      - Fusion3D (3D spatial-vertical coupling)

    Args:
        in_channels (int): number of radar channels (default 4: ZH,ZDR,KDP,RHOHV)
        base_dim    (int): base channel dimension (default 32)

    Input / Output:
        Input  → (B, in_channels, Z,   H,    W   )
        Output → (B, base_dim×4, Z,   H//4, W//4)
    """

    def __init__(self, in_channels: int = 4, base_dim: int = 32):
        super().__init__()
        d = base_dim
        self.latent_ch = d * 4

        self.stage1   = DownBlock2D(in_channels, d)      # 4   → d,   H     → H/2
        self.stage2   = DownBlock2D(d,           d * 2)  # d   → 2d,  H/2   → H/4
        self.stage3   = ResBlock2D(d * 2,        d * 4)  # 2d  → 4d   (no downsample)

        self.vertical = VerticalConv(d * 4)
        self.fusion   = Fusion3D(d * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, Z, H, W)
        Returns:
            latent: (B, base_dim×4, Z, H//4, W//4)
        """
        B, C, Z, H, W = x.shape

        # 2D processing — flatten Z into batch dimension
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B * Z, C, H, W)
        x2d = self.stage1(x2d)   # (B*Z, d,   H/2, W/2)
        x2d = self.stage2(x2d)   # (B*Z, 2d,  H/4, W/4)
        x2d = self.stage3(x2d)   # (B*Z, 4d,  H/4, W/4)

        _, C2, H2, W2 = x2d.shape
        x3d = x2d.view(B, Z, C2, H2, W2).permute(0, 2, 1, 3, 4)  # (B, 4d, Z, H/4, W/4)

        # 3D modeling
        xv  = self.vertical(x3d)           # vertical structure
        out = self.fusion(x3d + xv)        # 3D coupling
        return out
