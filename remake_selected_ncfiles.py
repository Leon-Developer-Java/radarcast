import numpy as np

RANKING_FILE = "signal_ranking.txt"
NC_DIR = "D:\PHD.雷达外推\data_NORCN"  # nc文件所在目录
EXTEND_FRAMES = 18

# 读取ranking
scores = []
filenames = []
with open(RANKING_FILE, "r") as f:
    next(f)  # 跳过header
    for line in f:
        parts = line.strip().split("\t")
        scores.append(float(parts[0]))
        filenames.append(parts[-1])

scores = np.array(scores)
print(f"Total files: {len(scores)}")
print(f"Score stats: min={scores.min():.4f}, max={scores.max():.4f}, "
      f"mean={scores.mean():.4f}, median={np.median(scores):.4f}")

# 打印更细的阈值分布
print("\n=== Score threshold statistics ===")
for threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    count = int(np.sum(scores >= threshold))
    size_gb = count * 234 * 3.5 / 1024
    print(f"score>={threshold:.2f}: {count:5d} files, ~{size_gb:8.1f} GB")

# 打印score分布直方图（文字版）
print("\n=== Score distribution ===")
bins = [0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0]
for i in range(len(bins)-1):
    count = int(np.sum((scores >= bins[i]) & (scores < bins[i+1])))
    bar = "█" * (count // 100)
    print(f"[{bins[i]:.2f}-{bins[i+1]:.2f}): {count:5d} {bar}")