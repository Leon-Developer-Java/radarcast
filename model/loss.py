"""
RadarLoss — Signal-Aware Composite Reconstruction Loss for 3D Radar Volumes.

    L_total = L1_signal_weighted
            + λ_v × L_vertical_gradient    (finite diff along Z)
            + λ_h × L_horizontal_gradient  (finite diff along H and W)

Signal-aware weighting (key fix for sparse radar data)
-------------------------------------------------------
Radar data is extremely sparse: most pixels are zero (clear sky), and
only a small fraction carry actual precipitation signal.  A plain L1 loss
has a trivial global minimum at "output all zeros", because:

    mean(|0 - target|)  ≈  sparsity × mean_signal_value  ≈  0.001

The model can therefore collapse to outputting zeros from the very first
epoch and never recover — exactly the "zero-solution collapse" observed
in training.

Fix: assign a per-pixel weight w(x,y,z) = 1 + (alpha-1) * I[target > thr]
     so signal pixels get weight `alpha` (default 20) and background
     pixels keep weight 1.  The weighted mean loss is:

    L1_w = mean(w * |pred - target|)

With alpha=20 the trivial zero-output now incurs a loss ~proportional to
the signal fraction × alpha × mean_signal_value, which is far from zero
and creates a strong gradient toward learning actual signal reconstruction.

Physical motivation for gradient terms
---------------------------------------
L_vertical_gradient  (λ_v, default 0.3)
    Penalises errors in the first-order vertical echo profile, i.e., how
    reflectivity changes with height. Preserves storm-top height, the
    radar bright band (melting layer), and the ZDR column.

L_horizontal_gradient  (λ_h, default 0.2)
    Penalises errors in the horizontal echo gradient (H and W directions).
    Preserves storm-cell boundaries, echo cores, and frontal boundaries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RadarLoss(nn.Module):
    """
    Signal-aware radar reconstruction loss.

    Args:
        lambda_v    (float): weight for vertical gradient loss   (default 0.3)
        lambda_h    (float): weight for horizontal gradient loss (default 0.2)
        signal_alpha (float): pixel weight multiplier for signal regions
                              (default 20.0 — signal pixels count 20× more).
                              Set to 1.0 to disable signal weighting.
        signal_thr  (float): normalised value threshold above which a pixel
                              is considered "signal" (default 0.02).
                              For normalised ZH in [0,1], 0.02 roughly
                              corresponds to very weak precipitation.
    """

    def __init__(
        self,
        lambda_v:     float = 0.3,
        lambda_h:     float = 0.2,
        signal_alpha: float = 5.0,
        signal_thr:   float = 0.02,
    ):
        super().__init__()
        self.lambda_v     = lambda_v
        self.lambda_h     = lambda_h
        self.signal_alpha = signal_alpha
        self.signal_thr   = signal_thr

    # ── internal helpers ──────────────────────────────────────────────────

    def _pixel_weights(self, target: torch.Tensor) -> torch.Tensor:
        """
        Per-pixel weight tensor.  Shape matches target: (B, C, Z, H, W).
        Background pixels → 1.0, signal pixels → signal_alpha.
        """
        signal_mask = (target > self.signal_thr).float()
        return 1.0 + (self.signal_alpha - 1.0) * signal_mask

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

    # ── forward ──────────────────────────────────────────────────────────

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Args:
            pred   : (B, C, Z, H, W) — reconstructed volume, values in [0,1]
            target : (B, C, Z, H, W) — ground-truth volume,  values in [0,1]

        Returns:
            dict with keys:
                loss       — total loss (scalar, used for backprop)
                l1         — signal-weighted pixel-level L1
                vertical   — vertical gradient L1
                horizontal — horizontal gradient L1 (mean of H and W)
        """
        # ── Signal-weighted pixel L1 ──────────────────────────────────────
        w  = self._pixel_weights(target)                 # (B, C, Z, H, W)
        l1 = (w * (pred - target).abs()).mean()

        # ── Vertical gradient L1 (along Z) ───────────────────────────────
        v_loss = F.l1_loss(
            self._vertical_grad(pred),
            self._vertical_grad(target),
        )

        # ── Horizontal gradient L1 (H and W, averaged) ───────────────────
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
