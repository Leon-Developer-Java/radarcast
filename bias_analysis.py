"""
bias_analysis.py
定量分析encoder-decoder重建的系统性偏差
分析维度：全局、逐通道、逐Z层、信号/背景分区
"""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RadarEncoder, RadarDecoder

# ══════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════
CKPT_PATH   = "runs/enc_dec/20260426_204157/best.pth"  # 改成实际路径
CASE_CSV    = "case_index_enc_dec.csv"
PATCH_DIR   = "radar_patches"
OUTPUT_DIR  = "bias_analysis"
BASE_DIM    = 32
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SIGNAL_THR  = 0.02      # 信号区域阈值
N_SAMPLES   = 300000       # 分析多少帧（太多太慢）
CHANNEL_NAMES = ["ZH", "ZDR", "KDP", "RHOHV"]
# ══════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 加载模型 ──────────────────────────────────────────
encoder = RadarEncoder(in_channels=4, base_dim=BASE_DIM).to(DEVICE)
decoder = RadarDecoder(in_ch=BASE_DIM*4, out_ch=4).to(DEVICE)
ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
# 兼容新格式 {"epoch":…, "val_loss":…, "model": state_dict} 和旧格式 (纯 state_dict)
state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
if isinstance(ckpt, dict) and "epoch" in ckpt:
    print(f"Checkpoint: epoch={ckpt['epoch']}  val_loss={ckpt.get('val_loss', float('nan')):.6f}")
encoder.load_state_dict({k.replace("encoder.", ""): v
                         for k, v in state_dict.items() if k.startswith("encoder.")})
decoder.load_state_dict({k.replace("decoder.", ""): v
                         for k, v in state_dict.items() if k.startswith("decoder.")})
encoder.eval()
decoder.eval()
print(f"Loaded checkpoint: {CKPT_PATH}")

# ── 加载数据 ──────────────────────────────────────────
df = pd.read_csv(CASE_CSV)
ts_cols = [f"t{i:02d}" for i in range(36)]
frame_paths = []
for _, row in df.iterrows():
    ri, ci = int(row["ri"]), int(row["ci"])
    for col in ts_cols:
        ts = str(int(float(row[col])))   # 去掉 pandas float 的 ".0" 后缀
        p = os.path.join(PATCH_DIR, f"{ts}_r{ri:03d}_c{ci:03d}.npy")
        if os.path.exists(p):
            frame_paths.append(p)
        if len(frame_paths) >= N_SAMPLES:
            break
    if len(frame_paths) >= N_SAMPLES:
        break

print(f"分析帧数: {len(frame_paths)}")

# ── 统计容器 ──────────────────────────────────────────
# 逐Z层的偏差统计
z_bias_signal = np.zeros((4, 30))   # (C, Z) 信号区域均值偏差
z_bias_bg     = np.zeros((4, 30))   # (C, Z) 背景区域均值偏差
z_mae_signal  = np.zeros((4, 30))   # (C, Z) 信号区域MAE
z_count       = np.zeros((4, 30))   # 样本计数

# 全局统计
global_bias   = np.zeros(4)         # 逐通道全局偏差
global_mae    = np.zeros(4)
global_rmse   = np.zeros(4)
global_bias_signal = np.zeros(4)    # 信号区域偏差
global_bias_bg     = np.zeros(4)    # 背景区域偏差

n_frames = 0

with torch.no_grad():
    for path in frame_paths:
        x = torch.from_numpy(
            np.load(path).astype(np.float32)
        ).unsqueeze(0).to(DEVICE)   # (1, 4, 30, 128, 128)

        latent = encoder(x)
        pred   = decoder(latent)    # (1, 4, 30, 128, 128)

        x_np    = x.cpu().numpy()[0]     # (4, 30, 128, 128)
        pred_np = pred.cpu().numpy()[0]
        diff    = pred_np - x_np         # 正=高估, 负=低估

        signal_mask = x_np > SIGNAL_THR  # (4, 30, 128, 128)
        bg_mask     = ~signal_mask

        # 逐通道全局统计
        for c in range(4):
            global_bias[c]  += diff[c].mean()
            global_mae[c]   += np.abs(diff[c]).mean()
            global_rmse[c]  += (diff[c] ** 2).mean()

            if signal_mask[c].sum() > 0:
                global_bias_signal[c] += diff[c][signal_mask[c]].mean()
            if bg_mask[c].sum() > 0:
                global_bias_bg[c]     += diff[c][bg_mask[c]].mean()

        # 逐Z层统计
        for c in range(4):
            for z in range(30):
                d  = diff[c, z]
                sm = signal_mask[c, z]
                bm = bg_mask[c, z]

                z_bias_bg[c, z] += d[bm].mean() if bm.sum() > 0 else 0
                if sm.sum() > 0:
                    z_bias_signal[c, z] += d[sm].mean()
                    z_mae_signal[c, z]  += np.abs(d[sm]).mean()
                z_count[c, z] += 1

        n_frames += 1

# ── 归一化 ────────────────────────────────────────────
if n_frames == 0:
    print("错误：未找到任何可用的 npy 文件，请检查 PATCH_DIR 和 CASE_CSV 路径。")
    sys.exit(1)
global_bias        /= n_frames
global_mae         /= n_frames
global_rmse         = np.sqrt(global_rmse / n_frames)
global_bias_signal /= n_frames
global_bias_bg     /= n_frames
z_bias_signal      /= np.maximum(z_count, 1)
z_bias_bg          /= np.maximum(z_count, 1)
z_mae_signal       /= np.maximum(z_count, 1)

# ── 打印全局统计 ──────────────────────────────────────
print("\n" + "="*60)
print("全局偏差统计 (pred - target)")
print("="*60)
print(f"{'通道':>6}  {'全局bias':>10}  {'信号bias':>10}  {'背景bias':>10}  "
      f"{'MAE':>8}  {'RMSE':>8}  {'物理bias(dBZ)':>13}")
for c, name in enumerate(CHANNEL_NAMES):
    phys_bias = global_bias_signal[c] * 85  # 反归一化到dBZ（ZH通道）
    print(f"{name:>6}  {global_bias[c]:>10.5f}  "
          f"{global_bias_signal[c]:>10.5f}  "
          f"{global_bias_bg[c]:>10.5f}  "
          f"{global_mae[c]:>8.5f}  "
          f"{global_rmse[c]:>8.5f}  "
          f"{phys_bias:>10.2f} dBZ")

print("\n结论:")
for c, name in enumerate(CHANNEL_NAMES):
    direction = "高估" if global_bias_signal[c] > 0 else "低估"
    print(f"  {name}: 信号区域系统性{direction} "
          f"{abs(global_bias_signal[c]):.5f} "
          f"({abs(global_bias_signal[c]*85):.2f} dBZ)")

# ── 绘图 ──────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(20, 14))
fig.suptitle(f"Bias Analysis — {n_frames} frames\n{CKPT_PATH}",
             fontsize=13, fontweight="bold")

z_levels = np.arange(30)

for c, name in enumerate(CHANNEL_NAMES):
    # 第1行：逐Z层信号区域偏差
    ax = axes[0, c]
    ax.plot(z_levels, z_bias_signal[c], color="#F44336",
            linewidth=2, label="Signal bias")
    ax.plot(z_levels, z_bias_bg[c],     color="#2196F3",
            linewidth=2, label="Background bias", linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.fill_between(z_levels, z_bias_signal[c], 0,
                    alpha=0.2, color="#F44336")
    ax.set_title(f"{name} — Bias per Z-level")
    ax.set_xlabel("Z level")
    ax.set_ylabel("Mean bias (pred − target)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 第2行：逐Z层信号区域MAE
    ax = axes[1, c]
    ax.bar(z_levels, z_mae_signal[c], color="#FF9800", alpha=0.8)
    ax.set_title(f"{name} — MAE per Z-level (signal only)")
    ax.set_xlabel("Z level")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.3)

    # 第3行：偏差分解饼图（信号高估/低估/背景高估/低估）
    ax = axes[2, c]
    sig_over  = max(global_bias_signal[c], 0)
    sig_under = max(-global_bias_signal[c], 0)
    bg_over   = max(global_bias_bg[c], 0)
    bg_under  = max(-global_bias_bg[c], 0)
    vals = [sig_over, sig_under, bg_over, bg_under]
    labels = ["Signal\nOverest.", "Signal\nUnderest.",
              "BG\nOverest.", "BG\nUnderest."]
    colors = ["#F44336", "#2196F3", "#FF9800", "#4CAF50"]
    vals_filtered = [(v, l, c2) for v, l, c2 in zip(vals, labels, colors) if v > 0]
    if vals_filtered:
        ax.pie([x[0] for x in vals_filtered],
               labels=[x[1] for x in vals_filtered],
               colors=[x[2] for x in vals_filtered],
               autopct="%1.1f%%", startangle=90)
    ax.set_title(f"{name} — Bias decomposition\n"
                 f"Global: {global_bias[c]:+.5f}")

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "bias_analysis.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n已保存图表: {out_path}")

# ── 逐Z层热力图 ───────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Signal-region Bias Heatmap per Z-level",
             fontsize=13, fontweight="bold")
for c, name in enumerate(CHANNEL_NAMES):
    ax = axes[c]
    data = z_bias_signal[c:c+1]   # (1, 30)
    im = ax.imshow(data, cmap="RdBu_r", aspect="auto",
                   vmin=-0.05, vmax=0.05)
    ax.set_title(f"{name}")
    ax.set_xlabel("Z level")
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, label="Bias")
plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "bias_heatmap.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"已保存热力图: {out2}")

print("\n分析完成！")