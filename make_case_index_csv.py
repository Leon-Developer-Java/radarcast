import re
import os
import csv
from datetime import datetime, timedelta

FILE_LIST = "selected_for_case.txt"
PATCH_DIR = "radar_patches"
OUTPUT_CSV = "case_index.csv"

WINDOW = 36
STRIDE = 6
INTERVAL = timedelta(minutes=6)

# 读取文件列表，按时间排序
with open(FILE_LIST) as f:
    nc_files = [l.strip() for l in f if l.strip()]

timestamps = []
for fpath in nc_files:
    m = re.search(r'(\d{14})', fpath)
    if m:
        ts = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        timestamps.append(ts)

timestamps.sort()

# 找连续段
segments = []
seg_start = 0
for i in range(1, len(timestamps)):
    if timestamps[i] - timestamps[i-1] != INTERVAL:
        segments.append(timestamps[seg_start:i])
        seg_start = i
segments.append(timestamps[seg_start:])

# patch位置
def compute_patch_starts(total_size, patch_size, stride):
    starts = []
    s = 0
    while s + patch_size <= total_size:
        starts.append(s)
        s += stride
    return starts

row_starts = compute_patch_starts(944, 128, 64)
col_starts = compute_patch_starts(1221, 128, 64)
n_ri = len(row_starts)  # 13
n_ci = len(col_starts)  # 18

# 生成索引
rows = []
case_id = 0

for seg in segments:
    n = len(seg)
    if n < WINDOW:
        continue
    # 滑动窗口
    start_indices = range(0, n - WINDOW + 1, STRIDE)
    for s in start_indices:
        window_ts = seg[s:s + WINDOW]  # 36个时间戳
        ts_strs = [ts.strftime("%Y%m%d%H%M%S") for ts in window_ts]
        for ri in range(n_ri):
            for ci in range(n_ci):
                rows.append({
                    "case_id":   f"{case_id:06d}",
                    "ri":        f"{ri:03d}",
                    "ci":        f"{ci:03d}",
                    "score":     "",   # Step3填入
                    **{f"t{i:02d}": ts for i, ts in enumerate(ts_strs)}
                })
                case_id += 1

# 写CSV
fieldnames = ["case_id", "ri", "ci", "score"] + [f"t{i:02d}" for i in range(WINDOW)]
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"大case数: {len(rows) // (n_ri * n_ci)}")
print(f"小case总数: {len(rows):,}")
print(f"  = {len(rows) // (n_ri * n_ci)}大case × {n_ri}×{n_ci}={n_ri*n_ci}个patch位置")
print(f"已保存到 {OUTPUT_CSV}")