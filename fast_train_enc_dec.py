"""
fast_train_enc_dec.py — 完整流程快速测试
用两个真实npy构造最小数据集，跑完整训练流程包括绘图、checkpoint、metrics
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv, json, time, logging

from model import RadarEncoder, RadarDecoder, RadarLoss

# ══════════════════════════════════════════════════════
#  测试配置（改这里）
# ══════════════════════════════════════════════════════
NPY_1      = "radar_patches/20250830235400_r012_c016.npy"
NPY_2      = "radar_patches/20250830235400_r012_c017.npy"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIM   = 16        # 小模型快速验证
BATCH_SIZE = 2
MAX_EPOCHS = 2
LR         = 3e-4
LAMBDA_V   = 0.3
LAMBDA_H   = 0.2
GRAD_CLIP  = 1.0
VIS_Z_LEVELS  = [5, 15, 25]
VIS_CHANNEL   = 0
RUN_DIR    = "runs/fast_test"
CHANNEL_NAMES = ["ZH", "ZDR", "KDP", "RHOHV"]
# ══════════════════════════════════════════════════════


def setup_logger(run_dir):
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    fmt    = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logger = logging.getLogger("fast_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fh = logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


# ── 最小Dataset：直接从npy路径列表加载 ──────────────────
class TinyDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return torch.from_numpy(
            np.load(self.paths[idx]).astype(np.float32)
        )


# ── 重建图 ───────────────────────────────────────────────
def plot_reconstruction(model, loader, device, run_dir, epoch):
    model.eval()
    with torch.no_grad():
        x = next(iter(loader))[:1].to(device)
        recon = model(x)

    x_np     = x.cpu().numpy()[0]      # (C, Z, H, W)
    recon_np = recon.cpu().numpy()[0]
    ch       = VIS_CHANNEL
    cname    = CHANNEL_NAMES[ch]

    fig, axes = plt.subplots(len(VIS_Z_LEVELS), 2,
                             figsize=(9, 3.5 * len(VIS_Z_LEVELS)), squeeze=False)
    fig.suptitle(f"Reconstruction — {cname} (Epoch {epoch})",
                 fontsize=13, fontweight="bold")

    for row, z in enumerate(VIS_Z_LEVELS):
        inp = x_np[ch, z]
        rec = recon_np[ch, z]
        vmin = min(inp.min(), rec.min())
        vmax = max(inp.max(), rec.max())

        im0 = axes[row, 0].imshow(inp, vmin=vmin, vmax=vmax, cmap="jet", origin="lower")
        axes[row, 0].set_title(f"Input  Z={z}")
        axes[row, 0].axis("off")
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)

        im1 = axes[row, 1].imshow(rec, vmin=vmin, vmax=vmax, cmap="jet", origin="lower")
        axes[row, 1].set_title(f"Reconstructed  Z={z}")
        axes[row, 1].axis("off")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    path = os.path.join(run_dir, f"reconstruction_epoch_{epoch:04d}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved reconstruction → {path}")
    return path


# ── loss曲线 ─────────────────────────────────────────────
def plot_loss_curves(history, run_dir):
    epochs = history["epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Fast Test Loss Curves", fontsize=14, fontweight="bold")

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
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(run_dir, "loss_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved loss curves → {path}")
    return path


# ── 单epoch ──────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, is_train):
    model.train(is_train)
    sums = {"loss": 0.0, "l1": 0.0, "vertical": 0.0, "horizontal": 0.0}
    n = 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for x in loader:
            x      = x.to(DEVICE, non_blocking=True)
            recon  = model(x)
            losses = criterion(recon, x)
            if is_train:
                optimizer.zero_grad()
                losses["loss"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            for k in sums:
                sums[k] += losses[k].item()
            n += 1
    d = max(n, 1)
    return {k: v / d for k, v in sums.items()}


# ══════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════
if __name__ == "__main__":

    run_dir = os.path.join(RUN_DIR, datetime.now().strftime("%Y%m%d_%H%M%S"))
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir)

    logger.info("=" * 60)
    logger.info("  Fast Train Test — Full Pipeline")
    logger.info(f"  Device   : {DEVICE}")
    logger.info(f"  BASE_DIM : {BASE_DIM}")
    logger.info(f"  Run dir  : {run_dir}")
    logger.info("=" * 60)

    # ── 验证npy ──────────────────────────────────────
    logger.info("\n[Data]")
    x1 = np.load(NPY_1).astype(np.float32)
    x2 = np.load(NPY_2).astype(np.float32)
    logger.info(f"  NPY_1 shape : {x1.shape}  range=[{x1.min():.3f}, {x1.max():.3f}]")
    logger.info(f"  NPY_2 shape : {x2.shape}  range=[{x2.min():.3f}, {x2.max():.3f}]")

    # ── 用两个npy重复构造小数据集（train用NPY_1，val用NPY_2）──
    # 重复8次模拟多个batch
    train_paths = [NPY_1] * 8
    val_paths   = [NPY_2] * 4
    ds_train = TinyDataset(train_paths)
    ds_val   = TinyDataset(val_paths)
    loader_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    loader_val   = DataLoader(ds_val,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    logger.info(f"  Train frames: {len(ds_train)}  Val frames: {len(ds_val)}")

    # ── 模型 ─────────────────────────────────────────
    logger.info("\n[Model]")
    encoder   = RadarEncoder(in_channels=4, base_dim=BASE_DIM)
    decoder   = RadarDecoder(in_ch=BASE_DIM * 4, out_ch=4)
    criterion = RadarLoss(lambda_v=LAMBDA_V, lambda_h=LAMBDA_H)

    class AutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def forward(self, x):
            return self.decoder(self.encoder(x))

    model = AutoEncoder().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Total params : {n_params:,}")
    logger.info(f"  Input  shape : (B, 4, 30, 128, 128)")
    logger.info(f"  Latent shape : (B, {BASE_DIM*4}, 30, 32, 32)")
    logger.info(f"  Output shape : (B, 4, 30, 128, 128)")

    # 前向传播验证
    with torch.no_grad():
        xtest  = torch.from_numpy(x1).unsqueeze(0).to(DEVICE)
        latent = encoder.to(DEVICE)(xtest)
        recon  = decoder.to(DEVICE)(latent)
        logger.info(f"  Forward OK: latent={latent.shape}  recon={recon.shape}")

    # ── 优化器 ────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=3, min_lr=1e-6)

    # ── 训练循环 ──────────────────────────────────────
    logger.info("\n[Training]")
    CSV_FIELDS = ["epoch", "lr", "train_loss", "train_l1", "train_v",
                  "train_h", "val_loss", "val_l1", "val_v", "val_h", "epoch_sec"]
    csv_path = os.path.join(run_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    history = {k: [] for k in ["epoch", "train_loss", "train_l1", "train_v",
                                 "train_h", "val_loss", "val_l1", "val_v", "val_h"]}
    best_val  = float("inf")
    ckpt_best = os.path.join(run_dir, "best.pth")
    ckpt_last = os.path.join(run_dir, "last.pth")

    logger.info(f"  {'Epoch':>5}  {'LR':>8}  {'TrainLoss':>10}  "
                f"{'ValLoss':>10}  {'Best':>10}  {'Sec':>6}")
    logger.info("  " + "-" * 58)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        tr = run_epoch(model, loader_train, criterion, optimizer, True)
        va = run_epoch(model, loader_val,   criterion, optimizer, False)
        scheduler.step(va["loss"])
        lr_now  = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # history
        # history["epoch"].append(epoch)
        # for k in ["train_loss", "train_l1", "train_v", "train_h"]:
        #     history[k].append(tr[k.split("_", 1)[1]])
        # for k in ["val_loss", "val_l1", "val_v", "val_h"]:
        #     history[k].append(va[k.split("_", 1)[1]])
        history["epoch"].append(epoch)
        history["train_loss"].append(tr["loss"])
        history["train_l1"].append(tr["l1"])
        history["train_v"].append(tr["vertical"])
        history["train_h"].append(tr["horizontal"])
        history["val_loss"].append(va["loss"])
        history["val_l1"].append(va["l1"])
        history["val_v"].append(va["vertical"])
        history["val_h"].append(va["horizontal"])

        # checkpoint
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save(model.state_dict(), ckpt_best)
            star = " ★"
        else:
            star = ""

        logger.info(f"  {epoch:>5}  {lr_now:.2e}  "
                    f"{tr['loss']:>10.6f}  {va['loss']:>10.6f}  "
                    f"{best_val:>10.6f}  {elapsed:>5.1f}s{star}")

        # metrics csv
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow({
                "epoch":      epoch,
                "lr":         f"{lr_now:.3e}",
                "train_loss": f"{tr['loss']:.6f}",
                "train_l1":   f"{tr['l1']:.6f}",
                "train_v":    f"{tr['vertical']:.6f}",
                "train_h":    f"{tr['horizontal']:.6f}",
                "val_loss":   f"{va['loss']:.6f}",
                "val_l1":     f"{va['l1']:.6f}",
                "val_v":      f"{va['vertical']:.6f}",
                "val_h":      f"{va['horizontal']:.6f}",
                "epoch_sec":  f"{elapsed:.1f}",
            })

        # 重建图（每epoch都画，因为只有2个epoch）
        plot_reconstruction(model, loader_val, DEVICE, run_dir, epoch)

        # 显存
        if DEVICE == "cuda":
            alloc = torch.cuda.memory_allocated() / 1024**3
            resv  = torch.cuda.memory_reserved()  / 1024**3
            logger.info(f"         GPU: allocated={alloc:.2f}GB  reserved={resv:.2f}GB")

    # ── 保存最终checkpoint和曲线 ──────────────────────
    torch.save(model.state_dict(), ckpt_last)
    plot_loss_curves(history, run_dir)

    # ── config.json ───────────────────────────────────
    cfg_dict = dict(
        BASE_DIM=BASE_DIM, BATCH_SIZE=BATCH_SIZE, MAX_EPOCHS=MAX_EPOCHS,
        LR=LR, LAMBDA_V=LAMBDA_V, LAMBDA_H=LAMBDA_H, GRAD_CLIP=GRAD_CLIP,
        DEVICE=DEVICE, n_params=n_params,
    )
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("  Fast test complete!")
    logger.info(f"  Best val loss : {best_val:.6f}")
    logger.info(f"  Outputs → {run_dir}/")
    logger.info(f"    best.pth  last.pth  metrics.csv")
    logger.info(f"    loss_curves.png  reconstruction_epoch_*.png")
    logger.info(f"    config.json  train.log")
    logger.info("=" * 60)