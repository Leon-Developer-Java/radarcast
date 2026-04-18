"""
RadarLoss — Composite reconstruction loss for 3D radar volumes.

    L_total = L1_pixel
            + λ_v × L_vertical_gradient    (finite diff along Z)
            + λ_h × L_horizontal_gradient  (finite diff along H and W)

Physical motivation
-------------------
L1_pixel
    Overall intensity accuracy. L1 is preferred over MSE for radar
    reconstruction because it is more robust to outliers (strong echo
    pixels are rare but important; MSE would under-penalise them).

L_vertical_gradient  (λ_v, default 0.3)
    Penalises errors in the first-order vertical echo profile, i.e., how
    reflectivity changes with height. Preserves storm-top height, the
    radar bright band (melting layer), and the ZDR column — all of which
    are diagnostically important for convection classification.

L_horizontal_gradient  (λ_h, default 0.2)
    Penalises errors in the horizontal echo gradient (H and W directions).
    Preserves storm-cell boundaries, echo cores, and frontal boundaries
    that are critical for nowcasting applications.

Improvement over user's original code
--------------------------------------
- Added horizontal gradient loss (H and W axes) to complement the
  existing vertical gradient, making the loss truly 3-directional.
- Used F.l1_loss() for gradient terms (equivalent to the original
  torch.mean(torch.abs(...)) but more readable and consistent).
- Separated λ_v and λ_h so each direction can be tuned independently.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RadarLoss(nn.Module):
    """
    Args:
        lambda_v (float): weight for vertical gradient loss   (default 0.3)
        lambda_h (float): weight for horizontal gradient loss (default 0.2)
    """

    def __init__(self, lambda_v: float = 0.3, lambda_h: float = 0.2):
        super().__init__()
        self.l1       = nn.L1Loss()
        self.lambda_v = lambda_v
        self.lambda_h = lambda_h

    @staticmethod
    def _vertical_grad(x: torch.Tensor) -> torch.Tensor:
        """First-order finite difference along Z axis (dim 2)."""
        return x[:, :, 1:, :, :] - x[:, :, :-1, :, :]

    @staticmethod
    def _horizontal_grad(x: torch.Tensor):
        """First-order finite differences along H (dim 3) and W (dim 4)."""
        dh = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]   # H direction
        dw = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]   # W direction
        return dh, dw

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Args:
            pred   : (B, C, Z, H, W) — reconstructed volume, values in [0,1]
            target : (B, C, Z, H, W) — ground-truth volume,  values in [0,1]

        Returns:
            dict with keys:
                loss       — total loss (scalar, used for backprop)
                l1         — pixel-level L1
                vertical   — vertical gradient L1
                horizontal — horizontal gradient L1 (mean of H and W)
        """
        # Pixel-level L1
        l1 = self.l1(pred, target)

        # Vertical gradient L1 (along Z)
        v_loss = F.l1_loss(
            self._vertical_grad(pred),
            self._vertical_grad(target),
        )

        # Horizontal gradient L1 (H and W, averaged)
        dh_p, dw_p = self._horizontal_grad(pred)
        dh_t, dw_t = self._horizontal_grad(target)
        h_loss = 0.5 * (F.l1_loss(dh_p, dh_t) + F.l1_loss(dw_p, dw_t))

        total = l1 + self.lambda_v * v_loss + self.lambda_h * h_loss

        return {
            "loss":       total,
            "l1":         l1,
            "vertical":   v_loss,
            "horizontal": h_loss,
        }
