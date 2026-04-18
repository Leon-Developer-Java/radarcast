import numpy as np
import pandas as pd
import os
from multiprocessing import Pool, cpu_count

PATCH_DIR = "radar_patches"
CASE_INDEX = "case_index.csv"
OUTPUT_CSV = "case_index_scored.csv"

# ZH区间权重（指数增长，和筛nc时一致）
ZH_BINS = [
    # ❌ 噪声区（基本忽略）
    (0.000, 0.375,    0),     # <20 dBZ

    # ✔ 弱降水（极低权重）
    (0.375, 0.529,    1),     # 20–35 dBZ

    # ✔ 对流（开始重要）
    (0.529, 0.706,   10),     # 35–50 dBZ

    # ✔ 强对流（关键）
    (0.706, 0.824,  100),     # 50–60 dBZ

    # ✔ 冰雹候选（非常关键）
    (0.824, 0.941,  500),     # 60–70 dBZ

    # ✔ 极端（冰雹核心）
    (0.941, 1.000, 1000),     # 70–75 dBZ
]

WINDOW = 36

def score_one_case(row):
    """计算一个小case的ZH得分"""
    case_id = row["case_id"]
    ri = row["ri"]
    ci = row["ci"]

    zh_vals = []
    missing = 0
    for i in range(WINDOW):
        ts = row[f"t{i:02d}"]
        fpath = os.path.join(PATCH_DIR, f"{ts}_r{ri}_c{ci}.npy")
        if not os.path.exists(fpath):
            missing += 1
            continue
        patch = np.load(fpath)   # (4, 30, 128, 128)
        zh = patch[0]            # ZH通道, (30, 128, 128), 已归一化到[0,1]
        zh_vals.append(zh)

    if len(zh_vals) == 0:
        return case_id, 0.0, missing

    zh_all = np.concatenate([z.flatten() for z in zh_vals])
    total = len(zh_all)

    score = 0.0
    for vmin, vmax, weight in ZH_BINS:
        count = np.sum((zh_all >= vmin) & (zh_all < vmax))
        score += (count / total) * weight

    # 强回波面积奖励（>=50 dBZ 像素占比的 sqrt，非线性放大存在感）
    # 目的：拉开"有强回波 case"与"纯弱回波 case"的得分差距
    strong_area = np.mean(zh_all >= 0.706)   # 0.706 ≈ 50 dBZ 归一化边界
    score += 500.0 * np.sqrt(strong_area)

    return case_id, float(score), missing


def worker(row_dict):
    return score_one_case(row_dict)


if __name__ == "__main__":

    # =========================================================
    # Step 3: 统计每个小case的ZH得分
    # =========================================================
    print("=== Step3: 统计每个小case的ZH得分 ===")
    df = pd.read_csv(CASE_INDEX, dtype=str)
    print(f"共 {len(df)} 个小case")

    rows = df.to_dict(orient="records")

    n_workers = min(32, cpu_count())
    print(f"使用 {n_workers} 核并行计算得分...")

    with Pool(processes=n_workers) as pool:
        results = pool.map(worker, rows)

    # 填入得分
    score_map = {r[0]: r[1] for r in results}
    missing_map = {r[0]: r[2] for r in results}
    df["score"] = df["case_id"].map(score_map)
    df["missing_frames"] = df["case_id"].map(missing_map)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"得分已保存到 {OUTPUT_CSV}")

    scores = df["score"].astype(float)
    print(f"\n得分统计:")
    print(f"  min={scores.min():.6f}, max={scores.max():.6f}")
    print(f"  mean={scores.mean():.6f}, median={scores.median():.6f}")

    # =========================================================
    # Step 4: 按score排序，丢弃低分小case
    # =========================================================
    print("\n=== Step4: 按score分布决定丢弃阈值 ===")

    # 打印细粒度分布（重点展开高分区间）
    bins = [0, 0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50,
            1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 999]
    labels = [
        "<0.001",   "0.001~0.005", "0.005~0.01",  "0.01~0.05",
        "0.05~0.10","0.10~0.20",   "0.20~0.50",
        "0.50~1",   "1~2",         "2~5",          "5~10",
        "10~20",    "20~50",       "50~100",       ">100",
    ]
    meanings = [
        "晴空/纯噪声",      "极稀疏弱回波",  "散点弱回波",    "弱层状雨",
        "中等层状雨",        "中强层状雨",    "有对流成分",
        "痕量对流核",        "孤立对流核",    "分散对流",       "组织化对流",
        "强对流系统",        "暴雨/超级单体", "大冰雹/极端",   "超极端",
    ]
    print(f"\n{'区间':>15}  {'数量':>7}  {'占比':>7}  {'气象含义'}")
    for i, label in enumerate(labels):
        mask = (scores >= bins[i]) & (scores < bins[i+1])
        count = mask.sum()
        meaning = meanings[i] if i < len(meanings) else ""
        print(f"{label:>15}  {count:>7}  {count/len(scores)*100:>6.2f}%  {meaning}")

    # 打印关键分位数
    pcts = [0, 25, 50, 75, 90, 95, 99, 100]
    print(f"\n关键分位数:")
    for p in pcts:
        print(f"  P{p:>3} = {scores.quantile(p/100):.4f}")

    # 丢弃阈值（根据分布决定，这里先设0.001，跑完再调整）
    DISCARD_THRESHOLD = 0.001
    df_filtered = df[df["score"].astype(float) >= DISCARD_THRESHOLD].copy()
    df_discarded = df[df["score"].astype(float) < DISCARD_THRESHOLD].copy()

    df_filtered.to_csv("case_index_filtered.csv", index=False)
    df_discarded.to_csv("case_index_discarded.csv", index=False)

    print(f"\n丢弃阈值: {DISCARD_THRESHOLD}")
    print(f"保留: {len(df_filtered):,} 个小case")
    print(f"丢弃: {len(df_discarded):,} 个小case")

    # =========================================================
    # Step 5: 训练时按score加权采样
    # =========================================================
    print("\n=== Step5: 计算训练采样权重 ===")

    # 将score映射为采样权重，用log放大低分样本权重，避免极端分化
    filtered_scores = df_filtered["score"].astype(float).values

    # 方法：log(1 + score) 归一化后作为权重
    log_scores = np.log1p(filtered_scores)
    weights = log_scores / log_scores.sum()
    df_filtered = df_filtered.copy()
    df_filtered["sample_weight"] = weights

    df_filtered.to_csv("case_index_weighted.csv", index=False)
    print(f"采样权重已写入 case_index_weighted.csv")

    # 打印权重分布
    print(f"\n权重统计:")
    print(f"  min={weights.min():.8f}, max={weights.max():.8f}")
    print(f"  高score样本权重 / 低score样本权重 = "
          f"{weights.max()/weights.min():.1f}x")

    print(f"\n训练时使用方式（PyTorch示例）:")
    print("""
    from torch.utils.data import WeightedRandomSampler
    weights = df['sample_weight'].values
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )
    """)