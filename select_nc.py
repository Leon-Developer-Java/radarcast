import netCDF4 as nc
import numpy as np
import glob
import os
import re
from multiprocessing import Pool

# ============================================================
# 配置
# ============================================================
NC_DIR = "D:\PHD.雷达外推\data_NORCN"
OUTPUT_RANKING = "signal_ranking.txt"
OUTPUT_SELECTED = "selected_nc_files.txt"

VAR_NAME = "observation.base_ref_cor_log"

# ZH区间权重（指数增长）
ZH_BINS = [
    (-10.0, 20.0,    1),
    ( 20.0, 35.0,    4),
    ( 35.0, 45.0,   16),
    ( 45.0, 55.0,   64),
    ( 55.0, 65.0,  256),
    ( 65.0, 75.0, 1024),
]

SCORE_THRESHOLD = 0.0001  # 触发帧的最低得分，跑完ranking后再调整
EXTEND_FRAMES   = 18      # 触发帧前后各扩展帧数，保证36步连续
# ============================================================


def extract_timestamp(fpath):
    m = re.search(r'(\d{14})', os.path.basename(fpath))
    return m.group(1) if m else None


def check_signal(fpath):
    try:
        ds = nc.Dataset(fpath, 'r')
        zh = np.ma.filled(ds.variables[VAR_NAME][:], fill_value=np.nan).astype(np.float32)
        ds.close()
        zh[zh == -999] = np.nan

        total = zh.size
        score = 0.0
        bin_counts = []
        for vmin, vmax, weight in ZH_BINS:
            count = int(np.sum((zh >= vmin) & (zh < vmax)))
            ratio = count / total
            score += ratio * weight
            bin_counts.append(ratio)

        return fpath, score, bin_counts
    except Exception as e:
        print(f"Failed: {os.path.basename(fpath)}, {e}")
        return fpath, 0.0, [0.0] * len(ZH_BINS)


if __name__ == "__main__":

    # --------------------------------------------------------
    # Step 1: 计算所有nc文件的得分
    # --------------------------------------------------------
    nc_files = sorted(glob.glob(os.path.join(NC_DIR, "*.nc")))
    print(f"Found {len(nc_files)} nc files")

    with Pool(processes=2) as pool:
        results = pool.map(check_signal, nc_files)

    # 按得分降序保存ranking
    results_by_score = sorted(results, key=lambda x: x[1], reverse=True)

    with open(OUTPUT_RANKING, "w") as f:
        f.write("score\t<20\t20-35\t35-45\t45-55\t55-65\t65-75\tfilename\n")
        for fpath, score, bin_counts in results_by_score:
            bins_str = "\t".join(f"{r:.6f}" for r in bin_counts)
            f.write(f"{score:.6f}\t{bins_str}\t{os.path.basename(fpath)}\n")

    print(f"\nSaved ranking to {OUTPUT_RANKING}")

    # 打印top20
    print(f"\n{'Score':>10}  {'<20':>7}  {'20-35':>7}  {'35-45':>7}  {'45-55':>7}  {'55-65':>7}  {'65-75':>7}  Filename")
    for fpath, score, bin_counts in results_by_score[:20]:
        bins_str = "  ".join(f"{r*100:>6.3f}%" for r in bin_counts)
        print(f"{score:>10.6f}  {bins_str}  {os.path.basename(fpath)}")

    # 打印不同阈值下的文件数量和预估空间
    print("\n=== Score threshold statistics ===")
    scores = [r[1] for r in results]
    for threshold in [0.0001, 0.0005, 0.001, 0.003, 0.005, 0.01]:
        count = sum(1 for s in scores if s >= threshold)
        size_gb = count * 234 * 3.5 / 1024
        print(f"score>={threshold}: {count} files, ~{size_gb:.1f} GB")

    # --------------------------------------------------------
    # Step 2: 按时间顺序找触发帧，前后扩展保证连续性
    # --------------------------------------------------------
    # 按时间戳排序
    results_by_time = sorted(results, key=lambda x: extract_timestamp(x[0]) or "")
    fpaths_by_time  = [r[0] for r in results_by_time]
    scores_by_time  = [r[1] for r in results_by_time]
    n = len(fpaths_by_time)

    # 标记需要保留的帧
    keep = set()
    trigger_count = 0
    for i, score in enumerate(scores_by_time):
        if score >= SCORE_THRESHOLD:
            trigger_count += 1
            # 前后各扩展EXTEND_FRAMES帧
            start = max(0, i - EXTEND_FRAMES)
            end   = min(n - 1, i + EXTEND_FRAMES)
            for j in range(start, end + 1):
                keep.add(j)

    print(f"\nTrigger frames (score>={SCORE_THRESHOLD}): {trigger_count}")
    print(f"Selected frames after extension (±{EXTEND_FRAMES}): {len(keep)}")
    print(f"Estimated storage: ~{len(keep) * 234 * 3.5 / 1024:.1f} GB")

    # 保存选中的nc文件列表（按时间顺序）
    selected = sorted([fpaths_by_time[i] for i in keep])
    with open(OUTPUT_SELECTED, "w") as f:
        for fpath in selected:
            f.write(fpath + "\n")

    print(f"Saved selected file list to {OUTPUT_SELECTED}")
    print(f"\nNext step: run process_nc.py on files in {OUTPUT_SELECTED}")