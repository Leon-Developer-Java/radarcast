import numpy as np
import os

RANKING_FILE = "signal_ranking.txt"
NC_DIR = "D:\PHD.雷达外推\data_NORCN"
OUTPUT_SELECTED = "selected_nc_files.txt"
SCORE_THRESHOLD = 0.35
EXTEND_FRAMES = 18

# 读取ranking，按时间顺序排列
filenames_by_score = []
scores_by_score = []
with open(RANKING_FILE, "r") as f:
    next(f)  # 跳过header
    for line in f:
        parts = line.strip().split("\t")
        scores_by_score.append(float(parts[0]))
        filenames_by_score.append(parts[-1])

# 按时间戳排序
paired = sorted(zip(filenames_by_score, scores_by_score), key=lambda x: x[0])
filenames_by_time = [p[0] for p in paired]
scores_by_time    = [p[1] for p in paired]
n = len(filenames_by_time)

# 找触发帧并扩展
keep = set()
trigger_count = 0
for i, score in enumerate(scores_by_time):
    if score >= SCORE_THRESHOLD:
        trigger_count += 1
        start = max(0, i - EXTEND_FRAMES)
        end   = min(n - 1, i + EXTEND_FRAMES)
        for j in range(start, end + 1):
            keep.add(j)

selected = sorted([filenames_by_time[i] for i in keep])

# 保存
with open(OUTPUT_SELECTED, "w") as f:
    for fname in selected:
        fpath = os.path.join(NC_DIR, fname)
        f.write(fpath + "\n")

print(f"Trigger frames (score>={SCORE_THRESHOLD}): {trigger_count}")
print(f"Selected frames after extension (±{EXTEND_FRAMES}): {len(selected)}")
print(f"Estimated storage: ~{len(selected) * 234 * 3.5 / 1024:.1f} GB")
print(f"Saved to {OUTPUT_SELECTED}")