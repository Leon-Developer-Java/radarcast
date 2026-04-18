"""
balance_dataset.py

根据 case_index_scored.csv 的得分分布，分别为以下两个任务生成训练集索引：

  1. Encoder-Decoder 训练集
     - 目标：各得分区间均衡采样，含低分背景样本
     - 输出：case_index_enc_dec.csv

  2. Diff 训练集
     - 目标：偏向高分强对流样本，低分少量保留以防模式崩塌
     - 输出：case_index_diff.csv

使用方法：
    python balance_dataset.py

训练时加权采样示例（PyTorch）：
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=df['sample_weight'].values,
        num_samples=len(df),
        replacement=True
    )
"""

import numpy as np
import pandas as pd

# ────────────────────── 配置 ──────────────────────

SCORED_CSV = "case_index_scored.csv"

# 细粒度分箱（高分区间展开，与 score.py 细分展示一致）
BINS = [
    0, 0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50,
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, float("inf"),
]
LABELS = [
    "<0.001",    "0.001~0.005", "0.005~0.01",  "0.01~0.05",
    "0.05~0.10", "0.10~0.20",   "0.20~0.50",
    "0.50~1",    "1~2",         "2~5",          "5~10",
    "10~20",     "20~50",       ">50",
]

# ── Encoder-Decoder ──────────────────────────────
# 每个 bin 最多采样数量
# None = 自动取各 bin 中最小值（最严格均衡，但若某 bin 极稀少会拉低总量）
# 推荐手动设置，让稀有 bin 保留全部，普通 bin 截断
ENC_DEC_N_PER_BIN = 800

# ── Diff ─────────────────────────────────────────
# 各 bin 的保留比例（低分少保留，高分全保留）
# 索引对应 LABELS 顺序；痕量对流(0.50~1)保留 30%，真正强对流全保留
DIFF_BIN_KEEP_RATIO = [
    0.02,   # <0.001        晴空/纯噪声，极少
    0.05,   # 0.001~0.005   极稀疏弱回波
    0.08,   # 0.005~0.01    散点弱回波
    0.10,   # 0.01~0.05     弱层状雨
    0.15,   # 0.05~0.10     中等层状雨
    0.25,   # 0.10~0.20     中强层状雨
    0.40,   # 0.20~0.50     有对流成分
    0.30,   # 0.50~1        痕量对流核（少保留，信噪比低）
    0.50,   # 1~2           孤立对流核
    0.80,   # 2~5           分散对流
    1.00,   # 5~10          组织化对流
    1.00,   # 10~20         强对流系统
    1.00,   # 20~50         暴雨/超级单体
    1.00,   # >50           极端对流（全保留）
]

SEED = 42

# ──────────────────────────────────────────────────


def assign_bin(score: float, bins: list) -> int:
    for i in range(len(bins) - 1):
        if score < bins[i + 1]:
            return i
    return len(bins) - 2


def print_distribution(df: pd.DataFrame, title: str):
    total = len(df)
    print(f"\n{'─'*50}")
    print(f"{title}  (共 {total:,} 条)")
    print(f"{'区间':>15}  {'数量':>7}  {'占比':>7}")
    for i, label in enumerate(LABELS):
        cnt = int((df["bin_idx"] == i).sum())
        print(f"{label:>15}  {cnt:>7}  {cnt/total*100:>6.2f}%")
    print(f"{'─'*50}")


def make_enc_dec(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """各 bin 均衡采样，适合 Encoder-Decoder 训练。"""
    bin_counts = [(df["bin_idx"] == i).sum() for i in range(len(LABELS))]
    nonempty = [c for c in bin_counts if c > 0]
    n_per_bin = ENC_DEC_N_PER_BIN or int(min(nonempty))

    print(f"\n[Encoder-Decoder] 每 bin 上限 = {n_per_bin}")
    print(f"{'区间':>15}  {'原始':>7}  {'采样':>7}")

    parts = []
    for i, label in enumerate(LABELS):
        pool = df[df["bin_idx"] == i]
        k = min(len(pool), n_per_bin)
        if k == 0:
            continue
        sampled = pool.sample(n=k, random_state=int(rng.integers(1_000_000)))
        parts.append(sampled)
        print(f"{label:>15}  {len(pool):>7}  {k:>7}")

    df_out = pd.concat(parts).reset_index(drop=True)

    # 采样权重：bin 内均匀，各 bin 等权（即 1 / bin_size / n_bins）
    bin_size_map = df_out.groupby("bin_idx").size().to_dict()
    n_bins_used = len(bin_size_map)
    df_out["sample_weight"] = df_out["bin_idx"].map(
        {k: 1.0 / (v * n_bins_used) for k, v in bin_size_map.items()}
    )
    # 归一化为概率
    df_out["sample_weight"] /= df_out["sample_weight"].sum()
    return df_out


def make_diff(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """高分偏向采样，适合 Diff 训练。"""
    print(f"\n[Diff] 各 bin 保留比例:")
    print(f"{'区间':>15}  {'原始':>7}  {'保留比':>8}  {'采样':>7}")

    parts = []
    for i, (label, ratio) in enumerate(zip(LABELS, DIFF_BIN_KEEP_RATIO)):
        pool = df[df["bin_idx"] == i]
        if len(pool) == 0:
            continue
        k = max(1, int(len(pool) * ratio))
        sampled = pool.sample(n=k, random_state=int(rng.integers(1_000_000)))
        parts.append(sampled)
        print(f"{label:>15}  {len(pool):>7}  {ratio:>8.0%}  {k:>7}")

    df_out = pd.concat(parts).reset_index(drop=True)

    # 采样权重：log(1 + score + eps) 归一化，让高分样本在训练中更频繁被选到
    # eps 保证 score=0 的背景样本也有非零权重（不会被完全屏蔽）
    EPS = 1e-4
    log_scores = np.log1p(df_out["score"].values + EPS)
    df_out["sample_weight"] = log_scores / log_scores.sum()
    return df_out


def analyze_score_detail(df: pd.DataFrame):
    """对 score 做细粒度分析，重点展开高分区间，辅助判断是否需要重新设计评分。"""
    scores = df["score"].values

    # ── 基本统计 ──────────────────────────────────────
    pcts = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    print("\n" + "═" * 55)
    print("详细得分分析（辅助判断评分规则是否合理）")
    print("─" * 55)
    print(f"{'分位数':>8}  {'score':>12}")
    for p in pcts:
        print(f"  P{p:>3}    {np.percentile(scores, p):>12.4f}")

    # ── 细粒度分箱（重点展开高分） ────────────────────
    detail_bins = [
        0, 0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50,
        1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, float("inf"),
    ]
    detail_labels = [
        "<0.001",   "0.001~0.005", "0.005~0.01", "0.01~0.05",
        "0.05~0.10","0.10~0.20",   "0.20~0.50",
        "0.50~1",   "1~2",         "2~5",         "5~10",
        "10~20",    "20~50",       "50~100",      ">100",
    ]
    total = len(scores)
    print("\n细粒度分箱分布:")
    print(f"{'区间':>15}  {'数量':>7}  {'占比':>7}  {'气象含义'}")
    meanings = [
        "晴空/纯噪声",
        "极稀疏弱回波",
        "散点弱回波",
        "弱层状雨",
        "中等层状雨",
        "中强层状雨",
        "有对流成分",
        # ≥0.50：开始有 ≥50 dBZ 像素
        "极少量对流核 (痕量≥50dBZ)",
        "孤立对流核",
        "分散对流 (多个核)",
        "组织化对流",
        "强对流系统",
        "暴雨/超级单体候选",
        "大冰雹/极端对流",
        "超极端（几乎不可能）",
    ]
    for i, label in enumerate(detail_labels):
        lo, hi = detail_bins[i], detail_bins[i + 1]
        mask = (scores >= lo) & (scores < hi)
        cnt = mask.sum()
        meaning = meanings[i] if i < len(meanings) else ""
        bar = "█" * min(30, int(cnt / total * 300))
        print(f"{label:>15}  {cnt:>7}  {cnt/total*100:>6.2f}%  {meaning}")

    # ── 得分为 0 的数量 ───────────────────────────────
    n_zero = (scores == 0.0).sum()
    print(f"\n  score 精确等于 0 的样本: {n_zero:,} 条 ({n_zero/total*100:.2f}%)")
    print(f"  score > 0 且 < 0.001:     {int(((scores > 0) & (scores < 0.001)).sum()):,} 条")
    print("═" * 55)

    # ── 给出建议 ─────────────────────────────────────
    n_gt50 = (scores > 50).sum()
    n_gt10 = (scores > 10).sum()
    n_gt2  = (scores > 2).sum()
    n_gt05 = (scores > 0.5).sum()
    print(f"\n  score>0.5  (有任意强回波像素):  {n_gt05:,} 条 ({n_gt05/total*100:.1f}%)")
    print(f"  score>2    (有组织化对流迹象):  {n_gt2:,} 条  ({n_gt2/total*100:.1f}%)")
    print(f"  score>10   (明确强对流系统):    {n_gt10:,} 条  ({n_gt10/total*100:.1f}%)")
    print(f"  score>50   (暴雨/超级单体):     {n_gt50:,} 条  ({n_gt50/total*100:.1f}%)")


def main():
    rng = np.random.default_rng(SEED)

    print("读取得分文件...")
    df = pd.read_csv(SCORED_CSV)
    df["score"] = df["score"].astype(float)
    df["bin_idx"] = df["score"].apply(lambda s: assign_bin(s, BINS))

    # 先做详细分析，判断评分规则是否合理
    analyze_score_detail(df)

    print_distribution(df, "原始分布（粗粒度）")

    # ── Encoder-Decoder ──────────────────────────────
    df_enc_dec = make_enc_dec(df, rng)
    df_enc_dec.to_csv("case_index_enc_dec.csv", index=False)
    print_distribution(df_enc_dec, "Encoder-Decoder 训练集（均衡）")
    print(f"→ 已保存 case_index_enc_dec.csv  ({len(df_enc_dec):,} 条)")

    # ── Diff ─────────────────────────────────────────
    df_diff = make_diff(df, rng)
    df_diff.to_csv("case_index_diff.csv", index=False)
    print_distribution(df_diff, "Diff 训练集（高分偏向）")
    print(f"→ 已保存 case_index_diff.csv  ({len(df_diff):,} 条)")

    # ── 权重统计 ─────────────────────────────────────
    print("\n[Encoder-Decoder] 采样权重统计:")
    w = df_enc_dec["sample_weight"].values
    print(f"  min={w.min():.2e}  max={w.max():.2e}  "
          f"max/min={w.max()/w.min():.1f}x")

    print("[Diff] 采样权重统计:")
    w = df_diff["sample_weight"].values
    ratio = w.max() / w.min() if w.min() > 0 else float("inf")
    print(f"  min={w.min():.2e}  max={w.max():.2e}  max/min={ratio:.1f}x")

    print("\n完成！")
    print("\n训练时 WeightedRandomSampler 示例:")
    print("""
  from torch.utils.data import WeightedRandomSampler
  # Encoder-Decoder
  df_ed = pd.read_csv('case_index_enc_dec.csv')
  sampler_ed = WeightedRandomSampler(
      weights=df_ed['sample_weight'].values,
      num_samples=len(df_ed),
      replacement=True,
  )
  # Diff
  df_d = pd.read_csv('case_index_diff.csv')
  sampler_diff = WeightedRandomSampler(
      weights=df_d['sample_weight'].values,
      num_samples=len(df_d),
      replacement=True,
  )
""")


if __name__ == "__main__":
    main()
