"""
bias_analysis_v2.py
═══════════════════════════════════════════════════════════════════════
Fixes vs v3:
  [BUG1] valid_frames count: now tracks unique files actually read,
         not "times a file was matched across cases" — uses a
         shared set of seen paths so duplicates are not double-counted.
  [BUG2] All Chinese text replaced with English.
  [BUG3] Layout: suptitle y-offset + tight_layout rect/pad tuned so
         titles never overlap subplot content.
═══════════════════════════════════════════════════════════════════════
"""
import os, sys, time, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
import multiprocessing as mp

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.encoder_kl import RadarEncoderKL
from model.decoder_kl import RadarDecoderKL

# ══════════════════════════════════════════════════════════════════════
#  Config
# ══════════════════════════════════════════════════════════════════════
CKPT_PATH     = "runs/enc_dec_kl/20260512_084404/best.pth"
CASE_CSV      = "case_index_scored.csv"
PATCH_DIR     = "radar_patches"
OUTPUT_DIR    = "bias_analysis_v2"
BASE_DIM      = 32
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE    = 8        # increase to 16 if VRAM allows
N_IO_WORKERS  = 2
MAX_CASES     = None     # None = all; set a small int for debug

CHANNEL_NAMES = ["ZH", "ZDR", "CC", "KDP"]
VAR_RANGES = {           # (phys_min, phys_max)  norm = (phys - min) / (max - min)
    0: (-10.0, 75.0),    # ZH   norm * 85  - 10   [dBZ]
    1: ( -4.0,  6.0),    # ZDR  norm * 10  -  4   [dB]
    2: (  0.0,  1.0),    # CC   norm * 1   +  0   [-]
    3: ( -2.0, 12.0),    # KDP  norm * 14  -  2   [deg/km]
}
PHYS_UNITS = ["dBZ", "dB", "-", "deg/km"]

# Score bins — identical to score.py Step4
SCORE_BINS = [
    (0,      0.001,  "Clear-air/noise"),
    (0.001,  0.005,  "Sparse weak echo"),
    (0.005,  0.01,   "Scattered weak echo"),
    (0.01,   0.05,   "Weak stratiform"),
    (0.05,   0.10,   "Moderate stratiform"),
    (0.10,   0.20,   "Strong stratiform"),
    (0.20,   0.50,   "Convective component"),
    (0.50,   1.0,    "Faint conv. core"),
    (1.0,    2.0,    "Isolated conv. core"),
    (2.0,    5.0,    "Scattered convection"),
    (5.0,    10.0,   "Organised convection"),
    (10.0,   20.0,   "Strong conv. system"),
    (20.0,   50.0,   "Heavy rain/supercell"),
    (50.0,   100.0,  "Large hail/extreme"),
    (100.0,  1e9,    "Ultra-extreme"),
]
N_BINS = len(SCORE_BINS)

# ══════════════════════════════════════════════════════════════════════
#  IO worker  (runs in subprocess — no CUDA here)
# ══════════════════════════════════════════════════════════════════════
def _load_patch_worker(args):
    """
    Load & validate all frames of one case.
    Returns:
        case_id  : str
        score    : float
        mean_patch: ndarray (4,30,128,128) or None
        n_valid  : int   — unique valid files loaded for this case
        n_skip   : int   — files skipped (missing / all-zero / NaN / OOB)
        read_paths: list[str] — paths that were successfully read
    """
    case_id, ri, ci, score, ts_list, patch_dir = args

    valid_patches = []
    read_paths    = []
    skipped       = 0

    for ts in ts_list:
        fpath = os.path.join(patch_dir, f"{ts}_r{ri:03d}_c{ci:03d}.npy")
        if not os.path.exists(fpath):
            skipped += 1
            continue
        try:
            patch = np.load(fpath).astype(np.float32)   # (4,30,128,128)
        except Exception:
            skipped += 1
            continue

        # Validation gate 1: all-zero patch
        if patch.max() < 1e-6:
            skipped += 1
            continue
        # Validation gate 2: NaN / Inf
        if not np.isfinite(patch).all():
            skipped += 1
            continue
        # Validation gate 3: out-of-range (normalised values should be in [-0.5, 1.5])
        if patch.min() < -0.5 or patch.max() > 1.5:
            skipped += 1
            continue

        valid_patches.append(patch)
        read_paths.append(fpath)

    if len(valid_patches) == 0:
        return case_id, score, None, 0, skipped, []

    mean_patch = np.mean(valid_patches, axis=0)   # (4,30,128,128)
    return case_id, score, mean_patch, len(valid_patches), skipped, read_paths


# ══════════════════════════════════════════════════════════════════════
#  Plotting helpers
# ══════════════════════════════════════════════════════════════════════
CH_COLORS  = ["#E53935", "#43A047", "#1E88E5", "#FB8C00"]
BIN_CMAP   = plt.cm.plasma

def _short_label(name, lo, hi):
    """Two-line x-tick label: score range on top, meaning below."""
    hi_str = f"{hi:.0f}" if hi < 1e8 else "inf"
    lo_str = f"{lo:.3g}"
    return f"{lo_str}-{hi_str}\n{name}"

def _save(fig, path, tight_rect=(0, 0, 1, 0.94), pad=2.5):
    """Consistent save: tight_layout with rect leaves room for suptitle."""
    fig.tight_layout(rect=tight_rect, pad=pad)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────
    print(f"Device: {DEVICE}")
    encoder = RadarEncoderKL(in_channels=4, base_dim=BASE_DIM).to(DEVICE)
    decoder = RadarDecoderKL(in_ch=encoder.latent_dim, out_ch=4).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    sd   = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(ckpt, dict) and "epoch" in ckpt:
        print(f"Checkpoint: epoch={ckpt['epoch']}  "
              f"val_loss={ckpt.get('val_loss', float('nan')):.6f}")
    encoder.load_state_dict({k.replace("encoder.", ""): v
                             for k, v in sd.items() if k.startswith("encoder.")})
    decoder.load_state_dict({k.replace("decoder.", ""): v
                             for k, v in sd.items() if k.startswith("decoder.")})
    encoder.eval(); decoder.eval()
    print(f"Model loaded: {CKPT_PATH}\n")

    # ── Load CSV ──────────────────────────────────────────────────────
    df = pd.read_csv(CASE_CSV, dtype=str)
    df["score"] = df["score"].astype(float)
    df["ri"]    = df["ri"].astype(int)
    df["ci"]    = df["ci"].astype(int)
    ts_cols = [f"t{i:02d}" for i in range(36)]
    if MAX_CASES is not None:
        df = df.head(MAX_CASES)
    print(f"Total cases: {len(df)}  "
          f"score range [{df['score'].min():.4f}, {df['score'].max():.4f}]")

    def get_bin(s):
        for i, (lo, hi, _) in enumerate(SCORE_BINS):
            if lo <= s < hi:
                return i
        return N_BINS - 1

    # ── Accumulators ──────────────────────────────────────────────────
    acc_bias  = np.zeros((N_BINS, 4))
    acc_mae   = np.zeros((N_BINS, 4))
    acc_rmse  = np.zeros((N_BINS, 4))
    acc_count = np.zeros(N_BINS, dtype=np.int64)  # valid cases per bin

    # BUG1 FIX: track unique file paths actually read (not per-case hit count)
    seen_paths      = set()
    total_skip_cnt  = 0
    total_cases_ok  = 0
    total_cases_empty = 0

    # ── Build task list ───────────────────────────────────────────────
    tasks = []
    for _, row in df.iterrows():
        ts_list = [str(int(float(row[c]))) for c in ts_cols if c in row.index]
        tasks.append((row["case_id"], row["ri"], row["ci"],
                      row["score"], ts_list, PATCH_DIR))

    print(f"Launching {N_IO_WORKERS} IO workers ...")
    t0 = time.time()

    batch_patches  = []
    batch_bin_idxs = []

    def flush_batch():
        if not batch_patches:
            return
        x_np  = np.stack(batch_patches, axis=0).astype(np.float32)
        x_t   = torch.from_numpy(x_np).to(DEVICE)
        with torch.no_grad():
            z, _kl = encoder(x_t)
            pred_t = decoder(z)
        pred_np = pred_t.cpu().numpy()
        diff_np = pred_np - x_np

        for i, bidx in enumerate(batch_bin_idxs):
            d = diff_np[i]                         # (4,30,128,128)
            for c in range(4):
                acc_bias[bidx, c]  += d[c].mean()
                acc_mae[bidx, c]   += np.abs(d[c]).mean()
                acc_rmse[bidx, c]  += (d[c] ** 2).mean()
            acc_count[bidx] += 1

        batch_patches.clear()
        batch_bin_idxs.clear()

    with mp.Pool(processes=N_IO_WORKERS) as pool:
        for result in pool.imap_unordered(_load_patch_worker, tasks, chunksize=4):
            case_id, score, mean_patch, n_valid, n_skip, read_paths = result

            # BUG1 FIX: accumulate unique paths only
            for p in read_paths:
                seen_paths.add(p)
            total_skip_cnt  += n_skip

            if mean_patch is None:
                total_cases_empty += 1
                continue

            total_cases_ok += 1
            bidx = get_bin(score)
            batch_patches.append(mean_patch)
            batch_bin_idxs.append(bidx)

            if len(batch_patches) >= BATCH_SIZE:
                flush_batch()

    flush_batch()

    elapsed = time.time() - t0
    print(f"\nInference done in {elapsed:.1f}s")

    # ── Data validation report ────────────────────────────────────────
    n_unique_files = len(seen_paths)
    print("\n" + "=" * 60)
    print("Data validation report")
    print("=" * 60)
    print(f"  Valid cases        : {total_cases_ok:,}")
    print(f"  Empty cases        : {total_cases_empty:,}  "
          f"(all frames missing / rejected)")
    print(f"  Unique valid files : {n_unique_files:,}  "
          f"(de-duplicated across all cases)")
    print(f"  Skipped frame slots: {total_skip_cnt:,}  "
          f"(missing / all-zero / NaN / out-of-range)")
    total_slots = len(tasks) * 36
    print(f"  Total frame slots  : {total_slots:,}")
    if total_slots > 0:
        print(f"  Slot hit rate      : "
              f"{(total_slots - total_skip_cnt) / total_slots * 100:.2f}%")

    if total_cases_ok == 0:
        print("\nERROR: No valid data loaded. Check PATCH_DIR and CASE_CSV.")
        sys.exit(1)

    # ── Normalise accumulators ─────────────────────────────────────────
    safe       = np.maximum(acc_count, 1)[:, None]
    mean_bias  = acc_bias  / safe
    mean_mae   = acc_mae   / safe
    mean_rmse  = np.sqrt(acc_rmse / safe)

    def to_phys(arr_norm, ch):
        vmin, vmax = VAR_RANGES[ch]
        return arr_norm * (vmax - vmin)

    # ── Print table ────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("Reconstruction error by score bin")
    print("=" * 90)
    for c, cname in enumerate(CHANNEL_NAMES):
        vmin, vmax = VAR_RANGES[c]
        scale = vmax - vmin
        unit  = PHYS_UNITS[c]
        print(f"\n[{cname}]  physical range [{vmin}, {vmax}] {unit}  "
              f"(norm x {scale:.0f} to recover physical)")
        print(f"  {'Meaning':<24} {'cases':>7}  "
              f"{'bias(norm)':>11} {'bias(phys)':>13}  "
              f"{'MAE(norm)':>10} {'MAE(phys)':>12}  "
              f"{'RMSE(norm)':>11}")
        print("  " + "-" * 93)
        for b, (lo, hi, name) in enumerate(SCORE_BINS):
            n = acc_count[b]
            if n == 0:
                continue
            bn = mean_bias[b, c];  bp = to_phys(bn, c)
            mn = mean_mae[b, c];   mp_ = to_phys(mn, c)
            rn = mean_rmse[b, c]
            print(f"  {name:<24} {n:>7,}  "
                  f"{bn:>+11.5f} {bp:>+10.3f} {unit}  "
                  f"{mn:>10.5f} {mp_:>9.3f} {unit}  "
                  f"{rn:>11.5f}")

    # ── Save CSV ───────────────────────────────────────────────────────
    rows = []
    for b, (lo, hi, name) in enumerate(SCORE_BINS):
        if acc_count[b] == 0:
            continue
        row = {"score_lo": lo, "score_hi": hi, "meaning": name,
               "n_cases": int(acc_count[b])}
        for c, cname in enumerate(CHANNEL_NAMES):
            scale = VAR_RANGES[c][1] - VAR_RANGES[c][0]
            row[f"{cname}_bias_norm"]  = float(mean_bias[b, c])
            row[f"{cname}_bias_phys"]  = float(mean_bias[b, c] * scale)
            row[f"{cname}_mae_norm"]   = float(mean_mae[b, c])
            row[f"{cname}_mae_phys"]   = float(mean_mae[b, c] * scale)
            row[f"{cname}_rmse_norm"]  = float(mean_rmse[b, c])
        rows.append(row)
    stats_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "score_bin_stats.csv")
    stats_df.to_csv(csv_path, index=False)
    print(f"\nCSV saved: {csv_path}")

    # ══════════════════════════════════════════════════════════════════
    #  Plots
    # ══════════════════════════════════════════════════════════════════
    valid_mask = acc_count > 0
    valid_idxs = np.where(valid_mask)[0]
    n_valid_bins = len(valid_idxs)

    # x-tick labels: short, all-ASCII
    xtick_labels = [
        _short_label(SCORE_BINS[i][2], SCORE_BINS[i][0], SCORE_BINS[i][1])
        for i in valid_idxs
    ]
    x = np.arange(n_valid_bins)

    bar_width  = 0.18
    bin_colors = BIN_CMAP(np.linspace(0.1, 0.9, n_valid_bins))

    fig_w = max(16, n_valid_bins * 1.1)   # adaptive width

    # ── Plot 1: Bias (normalised + physical), all channels ────────────
    fig, axes = plt.subplots(2, 1, figsize=(fig_w, 14))
    fig.suptitle(
        f"Reconstruction Bias by Score Bin  |  {total_cases_ok:,} cases\n"
        f"Checkpoint: {os.path.basename(CKPT_PATH)}",
        fontsize=12, fontweight="bold", y=0.98
    )
    for row_i, (ax, use_phys) in enumerate(zip(axes, [False, True])):
        for ci, (cname, col) in enumerate(zip(CHANNEL_NAMES, CH_COLORS)):
            offset = (ci - 1.5) * bar_width
            vals = mean_bias[valid_idxs, ci]
            if use_phys:
                vals = vals * (VAR_RANGES[ci][1] - VAR_RANGES[ci][0])
            ax.bar(x + offset, vals, width=bar_width,
                   label=cname, color=col, alpha=0.85, edgecolor="white")
        ax.axhline(0, color="black", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Bias (physical units)" if use_phys else "Bias (normalised)",
                      fontsize=9)
        ax.set_title("Mean Bias — physical units" if use_phys
                     else "Mean Bias — normalised", fontsize=10, pad=8)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
    _save(fig, os.path.join(OUTPUT_DIR, "bias_per_bin.png"),
          tight_rect=(0, 0, 1, 0.95), pad=3.0)

    # ── Plot 2: MAE (physical), one subplot per channel ───────────────
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, 14))
    fig.suptitle(
        f"MAE by Score Bin (physical units)  |  {total_cases_ok:,} cases\n"
        f"Checkpoint: {os.path.basename(CKPT_PATH)}",
        fontsize=12, fontweight="bold", y=0.98
    )
    for ci, ax in enumerate(axes.flat):
        scale = VAR_RANGES[ci][1] - VAR_RANGES[ci][0]
        unit  = PHYS_UNITS[ci]
        vals  = mean_mae[valid_idxs, ci] * scale
        ax.bar(x, vals, color=bin_colors, edgecolor="white", linewidth=0.4)
        ax.set_title(
            f"{CHANNEL_NAMES[ci]}  MAE  "
            f"[{VAR_RANGES[ci][0]}, {VAR_RANGES[ci][1]}] {unit}",
            fontsize=10, pad=8
        )
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(f"MAE ({unit})", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        max_i = int(np.argmax(vals))
        ax.annotate(
            f"max {vals[max_i]:.3f}",
            xy=(x[max_i], vals[max_i]),
            xytext=(0, 6), textcoords="offset points",
            ha="center", fontsize=7, color="red"
        )
    _save(fig, os.path.join(OUTPUT_DIR, "mae_per_bin.png"),
          tight_rect=(0, 0, 1, 0.94), pad=3.5)

    # ── Plot 3: RMSE heatmap (score bin × channel) ─────────────────
    fig, ax = plt.subplots(figsize=(fig_w, 6))
    fig.suptitle(
        f"RMSE Heatmap by Score Bin  |  {total_cases_ok:,} cases\n"
        f"Checkpoint: {os.path.basename(CKPT_PATH)}",
        fontsize=12, fontweight="bold", y=0.98
    )
    rmse_data = mean_rmse[valid_idxs]  # (n_valid_bins, 4)
    im = ax.imshow(rmse_data.T, cmap="YlOrRd", aspect="auto", origin="upper")
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(4))
    ax.set_yticklabels(CHANNEL_NAMES, fontsize=9)
    ax.set_title("RMSE (normalised) — Score bin × Channel", fontsize=10, pad=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02)
    cbar.set_label("RMSE (norm)", fontsize=8)
    # Annotate cells
    for i in range(n_valid_bins):
        for j in range(4):
            ax.text(i, j, f"{rmse_data[i, j]:.4f}",
                    ha="center", va="center", fontsize=6.5,
                    color="white" if rmse_data[i, j] > rmse_data.max() * 0.6 else "black")
    _save(fig, os.path.join(OUTPUT_DIR, "rmse_heatmap.png"),
          tight_rect=(0, 0, 1, 0.92), pad=3.0)

    # ── Plot 4: Case count distribution ───────────────────────────────
    fig, ax = plt.subplots(figsize=(fig_w, 6))
    fig.suptitle(
        f"Case count per score bin  |  {total_cases_ok:,} valid cases total\n"
        f"Checkpoint: {os.path.basename(CKPT_PATH)}",
        fontsize=12, fontweight="bold", y=0.98
    )
    bars = ax.bar(x, acc_count[valid_idxs],
                  color=plt.cm.viridis(np.linspace(0, 1, n_valid_bins)),
                  edgecolor="white")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Case count (log scale)", fontsize=9)
    ax.set_title("Distribution of cases across score bins", fontsize=10, pad=8)
    ax.grid(True, axis="y", alpha=0.3)
    for bar, n in zip(bars, acc_count[valid_idxs]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.15, str(int(n)),
                ha="center", fontsize=7)
    _save(fig, os.path.join(OUTPUT_DIR, "frame_score_distribution.png"),
          tight_rect=(0, 0, 1, 0.92), pad=2.5)

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\nDone. Output directory: {OUTPUT_DIR}/")
    print(f"  score_bin_stats.csv            — full numerical table")
    print(f"  bias_per_bin.png               — bias per bin, all channels")
    print(f"  mae_per_bin.png                — MAE per bin, per channel")
    print(f"  rmse_heatmap.png               — RMSE heatmap (score bin x channel)")
    print(f"  frame_score_distribution.png   — case count distribution")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)   # safe with CUDA
    main()