import netCDF4 as nc
import numpy as np
import os
import re
from multiprocessing import Pool, cpu_count

OUTPUT_DIR = "radar_patches"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FILE_LIST = "selected_for_case.txt"

VARIABLES = [
    "observation.base_ref_cor_log",
    "observation.base_zdr_cor_log",
    "observation.base_rhv_flt_lin",
    "observation.base_kdp_lsf_x_lin",
]

VAR_RANGES = {
    0: (-10.0, 75.0),  # ZH
    1: (-4.0,   6.0),  # ZDR
    2: (0.0,    1.0),  # CC
    3: (-2.0,  12.0),  # KDP
}

def compute_patch_starts(total_size, patch_size, stride):
    starts = []
    s = 0
    while s + patch_size <= total_size:
        starts.append(s)
        s += stride
    return starts

ROW_STARTS = compute_patch_starts(944, 128, 64)
COL_STARTS = compute_patch_starts(1221, 128, 64)

def process_one_file(fpath):
    fpath = fpath.strip()
    timestamp = re.search(r'(\d{14})', fpath).group(1)

    # 跳过已处理的文件
    sample_patch = os.path.join(OUTPUT_DIR, f"{timestamp}_r000_c000.npy")
    if os.path.exists(sample_patch):
        return f"SKIP: {timestamp}"

    try:
        ds = nc.Dataset(fpath, 'r')
        arrays = []
        for vname in VARIABLES:
            raw = ds.variables[vname][:]
            data = np.ma.filled(raw, fill_value=np.nan).astype(np.float32)
            data[data == -999] = np.nan
            arrays.append(data)
        ds.close()

        data_4d = np.stack(arrays, axis=0)  # (4, 30, 944, 1221)

        for i, (vmin, vmax) in VAR_RANGES.items():
            channel = data_4d[i]
            channel = np.clip(channel, vmin, vmax)
            channel = (channel - vmin) / (vmax - vmin)
            channel = np.nan_to_num(channel, nan=0.0)
            data_4d[i] = channel

        data_4d = data_4d.astype(np.float16)

        for ri, rs in enumerate(ROW_STARTS):
            for ci, cs in enumerate(COL_STARTS):
                patch = data_4d[:, :, rs:rs+128, cs:cs+128]
                fname = f"{timestamp}_r{ri:03d}_c{ci:03d}.npy"
                np.save(os.path.join(OUTPUT_DIR, fname), patch)

        return f"OK: {timestamp}"

    except Exception as e:
        return f"FAIL: {timestamp} | {e}"

if __name__ == "__main__":
    with open(FILE_LIST) as f:
        nc_files = [l.strip() for l in f if l.strip()]

    print(f"共 {len(nc_files)} 个nc文件待处理")
    print(f"每个文件生成 {len(ROW_STARTS) * len(COL_STARTS)} 个patch")
    print(f"预计总patch数: {len(nc_files) * len(ROW_STARTS) * len(COL_STARTS):,}")

    # 64核并行，限制为32避免内存和IO争用
    n_workers = min(32, cpu_count())
    print(f"使用 {n_workers} 核并行")

    with Pool(processes=n_workers) as pool:
        results = pool.map(process_one_file, nc_files)

    ok = sum(1 for r in results if r.startswith("OK"))
    skip = sum(1 for r in results if r.startswith("SKIP"))
    fail = sum(1 for r in results if r.startswith("FAIL"))

    print(f"\n完成: {ok} | 跳过: {skip} | 失败: {fail}")
    for r in results:
        if r.startswith("FAIL"):
            print(f"  {r}")