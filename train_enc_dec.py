"""
train_enc_dec.py — Radar Encoder-Decoder Training Script

Model
-----
    RadarEncoder:  (B, 4, 30, 128, 128) → latent (B, 128, 30, 32, 32)
    RadarDecoder:  latent               → (B, 4, 30, 128, 128)

Loss
----
    L = L1_pixel  +  λ_v × L_vertical_grad  +  λ_h × L_horizontal_grad

Usage (Linux server, background)
---------------------------------
    nohup python train_enc_dec.py > /dev/null 2>&1 &
    tail -f runs/enc_dec/<timestamp>/train.log

Dataset splits
--------------
    train  (70%)  — parameter optimisation
    val    (15%)  — early stopping & LR scheduling
    test   (15%)  — held-out final evaluation (never seen during training)

Output  (runs/enc_dec/<timestamp>/)
------
    best.pth                  ← best val checkpoint (saved whenever val improves)
    last.pth                  ← final epoch checkpoint
    epoch_XXXX.pth            ← per-epoch checkpoint (controlled by SAVE_EVERY)
    config.json               ← full experiment config
    metrics.csv               ← per-epoch metrics
    train.log                 ← plain-text log (tail-friendly)
    loss_curves.png           ← training curves (updated end of training)
    recon_epoch_XXXX.png      ← input vs reconstructed (saved every RECON_EVERY epochs)
"""

import os

# ── GPU selection: MUST be set before `import torch` ─────────────────
# PyTorch initialises CUDA at import time; setting CUDA_VISIBLE_DEVICES
# afterwards has no effect.
#
# IMPORTANT: CUDA default ordering is FASTEST_FIRST, which differs from
# nvidia-smi PCI-bus ordering.  Always set CUDA_DEVICE_ORDER=PCI_BUS_ID
# so that index numbers match nvidia-smi output.
#
# Server GPU map (nvidia-smi / PCI_BUS_ID ordering):
#   0 = RTX 2080 Ti  (11 GB, currently occupied)
#   1 = RTX A6000    (49 GB, ~39.7 GB free)   ← training target
#
# Override from shell (takes priority over setdefault):
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python train_enc_dec.py
os.environ.setdefault("CUDA_DEVICE_ORDER",    "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import sys
import csv
import json
import time
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RadarEncoder, RadarDecoder, RadarLoss


# ══════════════════════════════════════════════════════════════════════
#  Config
# ══════════════════════════════════════════════════════════════════════
class Config:
    # ── Data ──────────────────────────────────────────────────────────
    CASE_CSV        = "case_index_enc_dec.csv"
    PATCH_DIR       = "radar_patches"
    N_FRAMES        = 36
    MAX_MISSING     = 3
    # Dataset split ratios (must sum to 1.0)
    TRAIN_RATIO     = 0.70
    VAL_RATIO       = 0.15
    TEST_RATIO      = 0.15
    SEED            = 42

    # ── Model ─────────────────────────────────────────────────────────
    IN_CH           = 4          # ZH, ZDR, KDP, RHOHV
    BASE_DIM        = 32         # latent channels = BASE_DIM × 4 = 128

    # ── Training ──────────────────────────────────────────────────────
    # GPU is selected via CUDA_VISIBLE_DEVICES at the top of this file.
    # Memory note: encoder/decoder reshapes (B,C,Z,H,W)→(B*Z,C,H,W) for 2D convs,
    # so effective 2D batch = BATCH_SIZE × Z (30).  B=8 → 240 "images" per step.
    # On A6000 with ~38 GB free, B=8 uses ~18-22 GB (fwd+bwd+optimiser).
    # If OOM persists, reduce to B=4.  After verifying stable, may try B=16.
    BATCH_SIZE      = 8
    NUM_WORKERS     = 8
    MAX_EPOCHS      = 200
    LR              = 3e-4
    WEIGHT_DECAY    = 1e-5
    GRAD_CLIP       = 1.0

    # ── Loss ──────────────────────────────────────────────────────────
    LAMBDA_V        = 0.3
    LAMBDA_H        = 0.2

    # ── LR Scheduler ─────────────────────────────────────────────────
    LR_PATIENCE     = 8
    LR_FACTOR       = 0.5
    LR_MIN          = 1e-6

    # ── Early Stopping ────────────────────────────────────────────────
    ES_PATIENCE     = 20
    ES_MIN_DELTA    = 1e-6

    # ── Logging & Checkpoints ─────────────────────────────────────────
    LOG_INTERVAL    = 200        # print batch progress every N batches
    SAVE_EVERY      = 5          # save epoch_XXXX.pth every N epochs (0 = off)
    RECON_EVERY     = 1          # save reconstruction image every N epochs (0 = off)
    VIS_Z_LEVELS    = [5, 15, 25]
    VIS_CHANNEL     = 0          # 0=ZH, 1=ZDR, 2=KDP, 3=RHOHV

    # ── Output ────────────────────────────────────────────────────────
    RUN_BASE_DIR    = "runs/enc_dec"


CFG = Config()
CHANNEL_NAMES = ["ZH", "ZDR", "KDP", "RHOHV"]


# ══════════════════════════════════════════════════════════════════════
#  Dataset
# ══════════════════════════════════════════════════════════════════════
class RadarFrameDataset(Dataset):
    """
    Expands a case-level DataFrame into individual radar frames.

    Split must be done at *case* level (not frame level) before constructing
    this Dataset, to prevent temporal leakage between splits.

    Returns Tensor (C, Z, H, W) = (4, 30, 128, 128), values in [0, 1].
    """

    def __init__(self, df: pd.DataFrame, patch_dir: str,
                 n_frames: int = 36, max_missing: int = 3):
        df = df[df["missing_frames"].astype(int) <= max_missing].reset_index(drop=True)
        ts_cols = [f"t{i:02d}" for i in range(n_frames)]
        self.records: list[str] = []
        for _, row in df.iterrows():
            ri, ci = int(row["ri"]), int(row["ci"])
            for col in ts_cols:
                self.records.append(
                    os.path.join(patch_dir, f"{row[col]}_r{ri}_c{ci}.npy")
                )
        self._zero: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> torch.Tensor:
        try:
            return torch.from_numpy(np.load(self.records[idx]).astype(np.float32))
        except Exception:
            if self._zero is None:
                self._zero = torch.zeros(CFG.IN_CH, 30, 128, 128)
            return self._zero


# ══════════════════════════════════════════════════════════════════════
#  Autoencoder
# ══════════════════════════════════════════════════════════════════════
class RadarAutoencoder(nn.Module):
    def __init__(self, in_ch: int = 4, base_dim: int = 32):
        super().__init__()
        self.encoder = RadarEncoder(in_channels=in_ch, base_dim=base_dim)
        self.decoder = RadarDecoder(in_ch=base_dim * 4, out_ch=in_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ══════════════════════════════════════════════════════════════════════
#  Early Stopping
# ══════════════════════════════════════════════════════════════════════
class EarlyStopping:
    def __init__(self, patience: int, min_delta: float, ckpt_path: str):
        self.patience  = patience
        self.min_delta = min_delta
        self.ckpt_path = ckpt_path
        self.best_loss = float("inf")
        self.counter   = 0

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            torch.save(model.state_dict(), self.ckpt_path)
            return False
        self.counter += 1
        return self.counter >= self.patience


# ══════════════════════════════════════════════════════════════════════
#  Logging
# ══════════════════════════════════════════════════════════════════════
def setup_logger(run_dir: str) -> logging.Logger:
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    fmt    = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logger = logging.getLogger("enc_dec")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fh = logging.FileHandler(os.path.join(run_dir, "train.log"),
                             encoding="utf-8", mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def _log_architecture(logger, cfg: Config):
    """Log per-stage tensor shapes for the encoder-decoder pipeline."""
    B, C, Z, H, W = cfg.BATCH_SIZE, cfg.IN_CH, 30, 128, 128
    d = cfg.BASE_DIM

    SEP = "  " + "─" * 62
    logger.info("\n[Network Architecture]")
    logger.info(f"  {'Stage':<28} {'Module':<18} {'Output Shape'}")
    logger.info(SEP)

    # ── Encoder ──────────────────────────────────────────────────────
    logger.info(f"  {'Input':<28} {'─':<18} (B={B}, C={C}, Z={Z}, H={H}, W={W})")
    logger.info(f"  {'Reshape (fold Z→batch)':<28} {'─':<18} "
                f"(B·Z={B*Z}, C={C}, H={H}, W={W})")
    logger.info(f"  {'Encoder.stage1':<28} {'DownBlock2D':<18} "
                f"(B·Z={B*Z}, {d}, {H//2}, {W//2})  [stride-2 ↓H,W]")
    logger.info(f"  {'Encoder.stage2':<28} {'DownBlock2D':<18} "
                f"(B·Z={B*Z}, {d*2}, {H//4}, {W//4})  [stride-2 ↓H,W]")
    logger.info(f"  {'Encoder.stage3':<28} {'ResBlock2D':<18} "
                f"(B·Z={B*Z}, {d*4}, {H//4}, {W//4})")
    logger.info(f"  {'Reshape (unfold Z)':<28} {'─':<18} "
                f"(B={B}, {d*4}, Z={Z}, {H//4}, {W//4})")
    logger.info(f"  {'Encoder.vertical':<28} {'VerticalConv':<18} "
                f"(B={B}, {d*4}, Z={Z}, {H//4}, {W//4})  [Conv1D along Z + residual]")
    logger.info(f"  {'Encoder.fusion':<28} {'Fusion3D':<18} "
                f"(B={B}, {d*4}, Z={Z}, {H//4}, {W//4})  [Conv3D coupling H,W,Z]")
    logger.info(f"  {'  → Latent':<28} {'─':<18} "
                f"(B={B}, {d*4}, Z={Z}, H={H//4}, W={W//4})")

    # ── Decoder ──────────────────────────────────────────────────────
    logger.info(SEP)
    logger.info(f"  {'Decoder.vertical':<28} {'VerticalConv':<18} "
                f"(B={B}, {d*4}, Z={Z}, {H//4}, {W//4})  [same as encoder]")
    logger.info(f"  {'Decoder.fusion':<28} {'Fusion3D':<18} "
                f"(B={B}, {d*4}, Z={Z}, {H//4}, {W//4})")
    logger.info(f"  {'Reshape (fold Z→batch)':<28} {'─':<18} "
                f"(B·Z={B*Z}, {d*4}, {H//4}, {W//4})")
    logger.info(f"  {'Decoder.stage3':<28} {'UpBlock2D':<18} "
                f"(B·Z={B*Z}, {d*2}, {H//2}, {W//2})  [bilinear ↑H,W]")
    logger.info(f"  {'Decoder.stage2':<28} {'UpBlock2D':<18} "
                f"(B·Z={B*Z}, {d}, {H}, {W})  [bilinear ↑H,W]")
    logger.info(f"  {'Decoder.out (ResBlock)':<28} {'ResBlock2D':<18} "
                f"(B·Z={B*Z}, {d}, {H}, {W})")
    logger.info(f"  {'Decoder.out (head)':<28} {'Conv2d+Sigmoid':<18} "
                f"(B·Z={B*Z}, {C}, {H}, {W})")
    logger.info(f"  {'Reshape (unfold Z)':<28} {'─':<18} "
                f"(B={B}, C={C}, Z={Z}, H={H}, W={W})")
    logger.info(f"  {'  → Output':<28} {'─':<18} "
                f"(B={B}, C={C}, Z={Z}, H={H}, W={W})")
    logger.info(SEP)


# ══════════════════════════════════════════════════════════════════════
#  Visualisation
# ══════════════════════════════════════════════════════════════════════
def _plot_reconstruction(model: nn.Module, loader: DataLoader,
                         device: torch.device, run_dir: str,
                         epoch: int, z_levels: list,
                         channel: int = 0, split: str = "val") -> str:
    """
    Save input vs reconstructed comparison for one sample from `loader`.
    Rows = Z levels, Cols = [Input, Reconstructed, Difference].
    """
    model.eval()
    with torch.no_grad():
        x     = next(iter(loader))[:1].to(device)
        recon = model(x)

    x_np  = x.cpu().numpy()[0]
    r_np  = recon.cpu().numpy()[0]
    nz    = len(z_levels)
    ch    = channel
    cname = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"CH{ch}"

    fig, axes = plt.subplots(nz, 3, figsize=(13, 3.8 * nz), squeeze=False)
    fig.suptitle(
        f"Reconstruction — {cname}  |  {split.capitalize()} Split  |  Epoch {epoch}",
        fontsize=13, fontweight="bold",
    )

    for row, z in enumerate(z_levels):
        inp  = x_np[ch, z]
        rec  = r_np[ch, z]
        diff = np.abs(inp - rec)
        vmin = min(inp.min(), rec.min())
        vmax = max(inp.max(), rec.max())

        for col, (data, title, cmap, mn, mx) in enumerate([
            (inp,  f"Input   Z={z}",         "jet", vmin, vmax),
            (rec,  f"Reconstructed   Z={z}", "jet", vmin, vmax),
            (diff, f"|Diff|   Z={z}",        "hot", 0,    diff.max()),
        ]):
            im = axes[row, col].imshow(data, vmin=mn, vmax=mx,
                                       cmap=cmap, origin="lower")
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis("off")
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fname = f"recon_epoch_{epoch:04d}.png"
    path  = os.path.join(run_dir, fname)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def _plot_loss_curves(history: dict, run_dir: str) -> str:
    epochs = history["epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Encoder-Decoder Training Loss Curves", fontsize=14, fontweight="bold")

    panels = [
        ("Total Loss",               "train_loss", "val_loss"),
        ("Pixel L1 Loss",            "train_l1",   "val_l1"),
        ("Vertical Gradient Loss",   "train_v",    "val_v"),
        ("Horizontal Gradient Loss", "train_h",    "val_h"),
    ]
    for ax, (title, tr_key, va_key) in zip(axes.flat, panels):
        ax.plot(epochs, history[tr_key], label="Train", linewidth=1.5, color="#2196F3")
        ax.plot(epochs, history[va_key], label="Val",   linewidth=1.5,
                color="#F44336", linestyle="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=1)

    plt.tight_layout()
    path = os.path.join(run_dir, "loss_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ══════════════════════════════════════════════════════════════════════
#  Train / Val / Test epoch
# ══════════════════════════════════════════════════════════════════════
def run_epoch(model, loader, criterion, optimizer,
              device, cfg: Config, is_train: bool,
              epoch: int, logger, split: str) -> dict:
    """
    Run one epoch. Logs batch progress every cfg.LOG_INTERVAL batches.
    `optimizer` is ignored when is_train=False.
    """
    model.train(is_train)
    sums     = {"loss": 0.0, "l1": 0.0, "vertical": 0.0, "horizontal": 0.0}
    n_total  = len(loader)
    t_epoch  = time.time()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, x in enumerate(loader, start=1):
            t_batch = time.time()
            x       = x.to(device, non_blocking=True)
            recon   = model(x)
            losses  = criterion(recon, x)

            if is_train:
                optimizer.zero_grad()
                losses["loss"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                optimizer.step()

            for k in sums:
                sums[k] += losses[k].item()

            # ── Batch progress log ────────────────────────────────────
            if cfg.LOG_INTERVAL > 0 and batch_idx % cfg.LOG_INTERVAL == 0:
                avg_so_far = sums["loss"] / batch_idx
                elapsed    = time.time() - t_epoch
                eta        = elapsed / batch_idx * (n_total - batch_idx)
                logger.info(
                    f"  [{split:5s}] Epoch {epoch}  "
                    f"Batch {batch_idx:>6}/{n_total}  "
                    f"loss={losses['loss'].item():.5f}  "
                    f"avg={avg_so_far:.5f}  "
                    f"ETA {eta/60:.1f}min"
                )

    d = max(len(loader), 1)
    return {k: v / d for k, v in sums.items()}


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════
def main():
    cfg = CFG
    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)

    # ── Run directory ─────────────────────────────────────────────────
    run_dir   = os.path.join(cfg.RUN_BASE_DIR,
                             datetime.now().strftime("%Y%m%d_%H%M%S"))
    logger    = setup_logger(run_dir)
    ckpt_best = os.path.join(run_dir, "best.pth")
    ckpt_last = os.path.join(run_dir, "last.pth")
    ckpt_dir  = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    csv_path  = os.path.join(run_dir, "metrics.csv")

    W = 72
    logger.info("=" * W)
    logger.info("  Radar Encoder-Decoder — Training Run")
    logger.info(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Run dir   : {run_dir}")
    logger.info("=" * W)

    # ── Dataset — three-way case-level split ──────────────────────────
    logger.info("\n[Dataset]")
    assert abs(cfg.TRAIN_RATIO + cfg.VAL_RATIO + cfg.TEST_RATIO - 1.0) < 1e-6, \
        "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0"

    df = pd.read_csv(cfg.CASE_CSV)
    df = df.sample(frac=1, random_state=cfg.SEED).reset_index(drop=True)
    N  = len(df)
    n_test  = max(1, int(N * cfg.TEST_RATIO))
    n_val   = max(1, int(N * cfg.VAL_RATIO))
    n_train = N - n_val - n_test

    df_test  = df.iloc[:n_test].reset_index(drop=True)
    df_val   = df.iloc[n_test : n_test + n_val].reset_index(drop=True)
    df_train = df.iloc[n_test + n_val :].reset_index(drop=True)

    logger.info(f"  Source CSV   : {cfg.CASE_CSV}")
    logger.info(f"  Total cases  : {N:,}")
    logger.info(f"  Train cases  : {len(df_train):,}  ({cfg.TRAIN_RATIO:.0%})")
    logger.info(f"  Val cases    : {len(df_val):,}  ({cfg.VAL_RATIO:.0%})")
    logger.info(f"  Test cases   : {len(df_test):,}  ({cfg.TEST_RATIO:.0%})")

    logger.info("  Building frame index ...")
    ds_train = RadarFrameDataset(df_train, cfg.PATCH_DIR, cfg.N_FRAMES, cfg.MAX_MISSING)
    ds_val   = RadarFrameDataset(df_val,   cfg.PATCH_DIR, cfg.N_FRAMES, cfg.MAX_MISSING)
    ds_test  = RadarFrameDataset(df_test,  cfg.PATCH_DIR, cfg.N_FRAMES, cfg.MAX_MISSING)
    logger.info(f"  Train frames : {len(ds_train):,}")
    logger.info(f"  Val frames   : {len(ds_val):,}")
    logger.info(f"  Test frames  : {len(ds_test):,}  (held-out, evaluated after training)")

    pw = cfg.NUM_WORKERS > 0
    kw = dict(num_workers=cfg.NUM_WORKERS, pin_memory=True, persistent_workers=pw)
    loader_train = DataLoader(ds_train, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, drop_last=True, **kw)
    loader_val   = DataLoader(ds_val,   batch_size=cfg.BATCH_SIZE,
                              shuffle=False, **kw)
    loader_test  = DataLoader(ds_test,  batch_size=cfg.BATCH_SIZE,
                              shuffle=False, **kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = RadarAutoencoder(cfg.IN_CH, cfg.BASE_DIM).to(device)

    n_enc   = sum(p.numel() for p in model.encoder.parameters())
    n_dec   = sum(p.numel() for p in model.decoder.parameters())
    n_total = n_enc + n_dec

    logger.info("\n[Model]")
    logger.info(f"  Device         : {device}"
                + (f"  ({torch.cuda.get_device_name(0)})"
                   if device.type == "cuda" else ""))
    logger.info(f"  Encoder params : {n_enc:,}")
    logger.info(f"  Decoder params : {n_dec:,}")
    logger.info(f"  Total params   : {n_total:,}  "
                f"({n_total*4/1024**2:.1f} MB fp32)")

    _log_architecture(logger, cfg)

    # ── Loss ──────────────────────────────────────────────────────────
    criterion = RadarLoss(lambda_v=cfg.LAMBDA_V, lambda_h=cfg.LAMBDA_H).to(device)
    logger.info("\n[Loss Function]")
    logger.info(f"  L = L1_pixel")
    logger.info(f"    + {cfg.LAMBDA_V} × L_vertical_grad   (finite diff along Z axis)")
    logger.info(f"    + {cfg.LAMBDA_H} × L_horizontal_grad (finite diff along H,W axes)")

    # ── Optimiser ─────────────────────────────────────────────────────
    optimiser = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(
        optimiser, mode="min", factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE, min_lr=cfg.LR_MIN,
    )
    logger.info("\n[Optimiser]")
    logger.info(f"  AdamW  lr={cfg.LR:.1e}  weight_decay={cfg.WEIGHT_DECAY:.1e}")
    logger.info(f"  ReduceLROnPlateau  patience={cfg.LR_PATIENCE}"
                f"  factor={cfg.LR_FACTOR}  min_lr={cfg.LR_MIN:.1e}")
    logger.info(f"  Gradient clip norm : {cfg.GRAD_CLIP}")

    logger.info("\n[Early Stopping]")
    logger.info(f"  patience={cfg.ES_PATIENCE}  min_delta={cfg.ES_MIN_DELTA}")
    logger.info(f"  Checkpoint strategy :")
    logger.info(f"    best.pth          ← saved whenever val_loss improves")
    logger.info(f"    epoch_XXXX.pth    ← saved every {cfg.SAVE_EVERY} epochs "
                f"(in checkpoints/)")
    logger.info(f"    last.pth          ← saved after final epoch")

    # ── Save config ───────────────────────────────────────────────────
    cfg_dict = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
    cfg_dict.update({
        "n_train_cases": len(df_train), "n_val_cases": len(df_val),
        "n_test_cases":  len(df_test),
        "n_train_frames": len(ds_train), "n_val_frames": len(ds_val),
        "n_test_frames":  len(ds_test),
        "n_params_total": n_total,
        "device": str(device),
    })
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)

    # ── History & CSV ─────────────────────────────────────────────────
    early_stop = EarlyStopping(cfg.ES_PATIENCE, cfg.ES_MIN_DELTA, ckpt_best)
    history    = {k: [] for k in [
        "epoch", "lr",
        "train_loss", "train_l1", "train_v", "train_h",
        "val_loss",   "val_l1",   "val_v",   "val_h",
    ]}
    CSV_FIELDS = [
        "epoch", "lr",
        "train_loss", "train_l1", "train_v", "train_h",
        "val_loss",   "val_l1",   "val_v",   "val_h",
        "best_val", "es_counter", "epoch_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    # ── Training loop ─────────────────────────────────────────────────
    logger.info("\n" + "─" * W)
    logger.info(
        f"  {'Epoch':>5}  {'LR':>8}  "
        f"{'TrainLoss':>10}  {'L1':>8}  {'Vert':>8}  {'Horiz':>8}  "
        f"{'ValLoss':>10}  {'BestVal':>10}  {'ES':>3}  {'Sec':>6}"
    )
    logger.info("─" * W)

    t_start = time.time()

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        t0 = time.time()

        tr = run_epoch(model, loader_train, criterion, optimiser,
                       device, cfg, True,  epoch, logger, "train")
        va = run_epoch(model, loader_val,   criterion, optimiser,
                       device, cfg, False, epoch, logger, "val")

        scheduler.step(va["loss"])
        lr_now  = optimiser.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # ── History ──────────────────────────────────────────────────
        history["epoch"].append(epoch)
        history["lr"].append(lr_now)
        history["train_loss"].append(tr["loss"])
        history["train_l1"].append(tr["l1"])
        history["train_v"].append(tr["vertical"])
        history["train_h"].append(tr["horizontal"])
        history["val_loss"].append(va["loss"])
        history["val_l1"].append(va["l1"])
        history["val_v"].append(va["vertical"])
        history["val_h"].append(va["horizontal"])

        # ── Early stopping ───────────────────────────────────────────
        prev_best = early_stop.best_loss
        stopped   = early_stop.step(va["loss"], model)
        is_best   = early_stop.best_loss < prev_best

        # ── Periodic checkpoint ──────────────────────────────────────
        if cfg.SAVE_EVERY > 0 and epoch % cfg.SAVE_EVERY == 0:
            cp = os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pth")
            torch.save(model.state_dict(), cp)

        # ── CSV ───────────────────────────────────────────────────────
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow({
                "epoch":       epoch,
                "lr":          f"{lr_now:.3e}",
                "train_loss":  f"{tr['loss']:.6f}",
                "train_l1":    f"{tr['l1']:.6f}",
                "train_v":     f"{tr['vertical']:.6f}",
                "train_h":     f"{tr['horizontal']:.6f}",
                "val_loss":    f"{va['loss']:.6f}",
                "val_l1":      f"{va['l1']:.6f}",
                "val_v":       f"{va['vertical']:.6f}",
                "val_h":       f"{va['horizontal']:.6f}",
                "best_val":    f"{early_stop.best_loss:.6f}",
                "es_counter":  early_stop.counter,
                "epoch_sec":   f"{elapsed:.1f}",
            })

        # ── Epoch summary line ────────────────────────────────────────
        star = " ★" if is_best else "  "
        logger.info(
            f"  {epoch:>5}  {lr_now:.2e}  "
            f"{tr['loss']:>10.6f}  {tr['l1']:>8.6f}  "
            f"{tr['vertical']:>8.6f}  {tr['horizontal']:>8.6f}  "
            f"{va['loss']:>10.6f}  {early_stop.best_loss:>10.6f}  "
            f"{early_stop.counter:>3}  {elapsed:>5.1f}s{star}"
        )

        # ── Reconstruction image ──────────────────────────────────────
        if cfg.RECON_EVERY > 0 and epoch % cfg.RECON_EVERY == 0:
            p = _plot_reconstruction(model, loader_val, device, run_dir,
                                     epoch, cfg.VIS_Z_LEVELS, cfg.VIS_CHANNEL)
            logger.info(f"  [vis] Saved {os.path.basename(p)}")

        if stopped:
            logger.info(
                f"\n  [Early Stop] Val loss did not improve for "
                f"{cfg.ES_PATIENCE} epochs.  Stopping."
            )
            break

    # ── Post-training: test set evaluation ───────────────────────────
    total_time = time.time() - t_start
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    torch.save(model.state_dict(), ckpt_last)

    logger.info("\n[Test Set Evaluation]  (loading best.pth)")
    model.load_state_dict(torch.load(ckpt_best, map_location=device))
    test_m = run_epoch(model, loader_test, criterion, None,
                       device, cfg, False, 0, logger, "test")
    logger.info(
        f"  Test  loss={test_m['loss']:.6f}  "
        f"l1={test_m['l1']:.6f}  "
        f"vert={test_m['vertical']:.6f}  "
        f"horiz={test_m['horizontal']:.6f}"
    )

    # Save test reconstruction
    p = _plot_reconstruction(model, loader_test, device, run_dir,
                             best_epoch, cfg.VIS_Z_LEVELS, cfg.VIS_CHANNEL,
                             split="test")
    logger.info(f"  [vis] Test reconstruction saved: {os.path.basename(p)}")

    # Loss curves
    lc = _plot_loss_curves(history, run_dir)

    # ── Summary ───────────────────────────────────────────────────────
    logger.info("\n" + "=" * W)
    logger.info("  Training Complete")
    logger.info(f"  Total wall time   : {total_time/60:.1f} min  ({total_time:.0f} s)")
    logger.info(f"  Epochs trained    : {epoch}")
    logger.info(f"  Best epoch (val)  : {best_epoch}")
    logger.info(f"  Best val loss     : {early_stop.best_loss:.6f}")
    logger.info(f"  Final val loss    : {history['val_loss'][-1]:.6f}")
    logger.info(f"  Test loss         : {test_m['loss']:.6f}")
    logger.info(f"  Best checkpoint   → {ckpt_best}")
    logger.info(f"  Final checkpoint  → {ckpt_last}")
    logger.info(f"  Epoch checkpoints → {ckpt_dir}/")
    logger.info(f"  Metrics CSV       → {csv_path}")
    logger.info(f"  Loss curves       → {lc}")
    logger.info("=" * W)


if __name__ == "__main__":
    main()
