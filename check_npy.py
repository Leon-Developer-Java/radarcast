import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import os
import re

NC_FILE = "Z_RADR_I_NORCN_20250830223000_O_DOR_MOC_CAP_FMT.nc"
PATCH_DIR = "radar_patches"

VARIABLES = [
    "observation.base_ref_cor_log",
    "observation.base_zdr_cor_log",
    "observation.base_rhv_flt_lin",
    "observation.base_kdp_lsf_x_lin",
]
VAR_NAMES = ["ZH", "ZDR", "CC", "KDP"]

timestamp = re.search(r'(\d{14})', NC_FILE).group(1)

row_starts = list(range(0, 944 - 128 + 1, 64))
col_starts = list(range(0, 1221 - 128 + 1, 64))
n_rows = len(row_starts)
n_cols = len(col_starts)


def show_nc(var_idx=0, level=0):
    """显示NC全图"""
    ds = nc.Dataset(NC_FILE, 'r')
    data = np.ma.filled(ds.variables[VARIABLES[var_idx]][level], fill_value=np.nan).astype(np.float32)
    ds.close()
    data[data == -999] = np.nan

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(data.T, origin='lower', cmap='jet', aspect='auto')
    plt.colorbar(im, ax=ax)
    ax.set_title(f"NC Full Map | {VAR_NAMES[var_idx]} | Level {level} | {timestamp}")
    ax.set_xlabel("Row")
    ax.set_ylabel("Col")
    plt.tight_layout()
    plt.savefig(f"nc_{VAR_NAMES[var_idx]}_lev{level}.png", dpi=150)
    plt.show()
    print(f"Saved nc_{VAR_NAMES[var_idx]}_lev{level}.png")


def show_all_patches(var_idx=0, level=0):
    fig, axes = plt.subplots(n_cols, n_rows, figsize=(n_rows * 2, n_cols * 2))
    fig.suptitle(f"All Patches | {VAR_NAMES[var_idx]} | Level {level} | {timestamp}\n"
                 f"Horizontal: {n_rows} x Vertical: {n_cols}", fontsize=12)

    all_vals = []
    patches_data = {}
    for ri in range(n_rows):
        for ci in range(n_cols):
            fname = f"{timestamp}_r{ri:03d}_c{ci:03d}.npy"
            fpath = os.path.join(PATCH_DIR, fname)
            if not os.path.exists(fpath):
                continue
            data = np.load(fpath)[var_idx, level]  # (128, 128)
            patches_data[(ri, ci)] = data
            valid = data[~np.isnan(data)]
            if len(valid) > 0:
                all_vals.extend([valid.min(), valid.max()])

    vmin = min(all_vals) if all_vals else 0
    vmax = max(all_vals) if all_vals else 1

    for ri in range(n_rows):
        for ci in range(n_cols):
            ax = axes[n_cols - 1 - ci, ri]  # ci→行(纵向), ri→列(横向)
            if (ri, ci) in patches_data:
                ax.imshow(patches_data[(ri, ci)].T, origin='lower', cmap='jet',
                          aspect='auto', vmin=vmin, vmax=vmax)
            ax.set_title(f"r{ri:02d}c{ci:02d}", fontsize=5)
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"all_patches_{VAR_NAMES[var_idx]}_lev{level}.png", dpi=150)
    plt.show()
    print(f"Saved all_patches_{VAR_NAMES[var_idx]}_lev{level}.png")


# ===== 调用 =====
show_nc(var_idx=0, level=0)
show_all_patches(var_idx=0, level=0)