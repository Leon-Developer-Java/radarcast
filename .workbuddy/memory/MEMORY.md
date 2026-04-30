# MEMORY.md — 项目长期记忆

## 项目背景
- **数据集**：NORCN 雷达组网拼图（中国气象科学研究院出品）
- **格式**：NetCDF4，版本 3.0，生产者 wuchong@cma.gov.cn
- **时间分辨率**：6 分钟/帧
- **空间范围**：110°E–124°E, 34°N–42.5°N（华北/华东区域）
- **空间分辨率**：约 1 km，格点 944(纬) × 1221(经)
- **仰角层数**：30 层
- **雷达站点数**：37 个
- **筛选后**：1270 个 NC 文件，123 个时间 case

## NC 文件主要变量
| 变量名 | 含义 | shape |
|--------|------|-------|
| observation.base_ref_cor_log | 反射率 Z (dBZ) | (30, 944, 1221) |
| observation.base_vel_raw_lin | 径向速度 V (m/s) | (30, 944, 1221) |
| observation.base_zdr_cor_log | 差分反射率 ZDR (dB) | (30, 944, 1221) |
| observation.base_rhv_flt_lin | 相关系数 RhoHV | (30, 944, 1221) |
| observation.base_kdp_lsf_x_lin | 比差分相位 KDP (°/km) | (30, 944, 1221) |
| observation.prdt_crf_raw_log | 组合反射率 CRF (dBZ) | (1, 944, 1221) |
| observation.prdt_qpe_01h_lin | 1h 累积降水 QPE (mm) | (1, 944, 1221) |

## 完整数据流水线

### Phase 1: 数据筛选与预处理
1. **`select_nc.py`** — NC 文件信号评分与筛选
   - 对所有 NC 文件按 ZH 分箱加权打分（6 个 dBZ 区间，指数权重 1/4/16/64/256/1024）
   - 输出 `signal_ranking.txt`（所有文件评分排序）和 `selected_nc_files.txt`（选中文件列表）
   - 触发帧阈值 0.0001，前后各扩展 18 帧保证 36 帧连续性

2. **`remake_selected_ncfiles.py`** — 从 ranking 重新筛选（阈值调为 0.35）

3. **`estimate_rom.py`** — 统计 ranking 中不同阈值下的文件数量和存储估算

4. **`min_max_value.py`** — 统计所有 NC 文件中四个变量的全局 min/max
   - ZH: [-10, 75], ZDR: [-4, 6], CC: [0, 1], KDP: [-2, 12]

5. **`process_nc.py`** — NC → npy 切片
   - 读取 `selected_for_case.txt` 中的 NC 文件
   - 提取 4 个变量 (ZH/ZDR/CC/KDP)，归一化到 [0,1]
   - 切成 128×128 patches，stride=64
   - 行方向 13 个 patch (944→0,64,...,768)，列方向 18 个 patch (1221→0,64,...,1152)
   - 每个 patch 存为 float16 npy，shape (4, 30, 128, 128)
   - 输出到 `radar_patches/` 目录
   - 多进程并行（32 核）

6. **`check_npy.py`** — 可视化验证 NC→npy 切片正确性
   - 对比原始 NC 全图与 patch 拼接图

### Phase 2: Case 索引构建与评分
7. **`make_case_index_csv.py`** — 构建时间序列 case 索引
   - 36 帧滑窗（WINDOW=36），步长 6（STRIDE=6）
   - 每个 case 包含 (ri, ci) 定位的 patch 位置
   - 输出 `case_index.csv`

8. **`score.py`** — 为每个小 case 打分
   - ZH 分箱加权打分（归一化后 6 个区间，权重 0/1/10/100/500/1000）
   - 强回波面积奖励：score += 500 × √(≥50dBZ 像素占比)
   - 输出 `case_index_scored.csv`、`case_index_filtered.csv`、`case_index_discarded.csv`、`case_index_weighted.csv`
   - 丢弃阈值 DISCARD_THRESHOLD = 0.001

9. **`filter_frames.py`** — 帧级信号扫描
   - 遍历 case 中每个 npy，计算 zh_max、zh_nonzero_frac、has_signal
   - 输出 `frame_index_enc_dec.csv`

10. **`balance_dataset.py`** — 为两个任务生成均衡训练集
    - **Encoder-Decoder**：各得分区间均衡采样，每 bin 最多 800 条 → `case_index_enc_dec.csv`
    - **Diff**：高分偏向采样，低分区间仅保留 2%~40% → `case_index_diff.csv`
    - 两套数据集分别附带 sample_weight 列，用于 WeightedRandomSampler

### Phase 3: 模型架构（model/）
11. **`model/encoder.py`** — RadarEncoder
    - 输入 (B, 4, 30, 128, 128) → 潜在表示 (B, 128, 30, 32, 32)
    - Stage1: DownBlock2D (4→32, H→H/2)
    - Stage2: DownBlock2D (32→64, H/2→H/4)
    - Stage3: ResBlock2D (64→128)
    - VerticalConv: Conv1D 沿 Z 轴建模垂直回波结构（风暴顶高、亮带、ZDR 柱）
    - Fusion3D: Conv3D 3×3×3 耦合水平与垂直特征
    - 关键设计：Z 维 fold 进 batch 做 2D 卷积，展开后做 3D 处理

12. **`model/decoder.py`** — RadarDecoder（对称结构）
    - 输入 (B, 128, 30, 32, 32) → 输出 (B, 4, 30, 128, 128)
    - VerticalConv + Fusion3D（与 encoder 对称）
    - UpBlock2D: 双线性上采样 + Conv2d（避免转置卷积棋盘伪影）
    - 输出头: ResBlock2D + Conv2d(1×1) + Sigmoid（归一化输出 [0,1]）

13. **`model/loss.py`** — RadarLoss（信号感知复合损失）
    - L_total = L1_signal_weighted + λ_v × L_vertical_grad + λ_h × L_horizontal_grad
    - 信号感知加权：w(x) = 1 + (α-1) × I[target > thr]，signal_alpha=20, thr=0.02
    - 解决稀疏雷达数据"零解崩塌"问题（plain L1 的全局最优是输出全零）
    - 垂直梯度损失：保持风暴顶高、亮带等垂直结构
    - 水平梯度损失：保持风暴边界、回波核心

### Phase 4: 训练与推理
14. **`train_enc_dec.py`** — 完整训练脚本
    - RadarAutoencoder = RadarEncoder + RadarDecoder
    - 数据集 RadarFrameDataset：case 级 70/15/15 分割（防时间泄漏）
    - 两级过滤：case score ≥ 0.001 → frame ZH max ≥ 0.02
    - 优化器：AdamW (lr=3e-4, wd=1e-5), ReduceLROnPlateau (patience=8)
    - 早停：patience=20
    - 梯度裁剪：1.0
    - GPU: 默认 CUDA_VISIBLE_DEVICES=1 (A6000 49GB)
    - 输出: runs/enc_dec/<timestamp>/ 下 best.pth/last.pth/metrics.csv/loss_curves.png/recon_*.png

15. **`fast_train_enc_dec.py`** — 快速测试脚本
    - 用 2 个真实 npy 构造最小数据集，验证完整训练流程
    - BASE_DIM=16, 2 epochs

16. **`infer_enc_dec.py`** — 推理与可视化
    - 自动查找最新 best.pth
    - 三种可视化图：
      - Fig1: Z-Max 组合反射率（原图 vs 重建 vs 差异）
      - Fig2: 全部 30 层 Z-level 对比
      - Fig3: 垂直剖面 (Z-W 切片)
    - 输出 MAE/RMSE 指标

## 数据归一化参数
| 变量 | 原始范围 | 归一化公式 |
|------|----------|-----------|
| ZH | [-10, 75] dBZ | clip → (x-(-10))/(75-(-10)) |
| ZDR | [-4, 6] dB | clip → (x-(-4))/(6-(-4)) |
| CC | [0, 1] | clip → x/1 |
| KDP | [-2, 12] °/km | clip → (x-(-2))/(12-(-2)) |

## 技术环境
- Python 3.12.7，PyTorch, netCDF4 1.7.3, numpy, pandas, matplotlib
- 工作目录：`d:\PHD.雷达外推\data_NORCN\`
- 服务器 GPU: RTX 2080 Ti (11GB, GPU0) + RTX A6000 (49GB, GPU1)

## 关键设计决策
- 稀疏数据"零解崩塌"：通过 signal_alpha=20 加权 + 两级数据过滤解决
- 3D 卷积策略：Z 维 fold 进 batch 做 2D → VerticalConv 做 1D → Fusion3D 做 3D，平衡感受野与显存
- Patch 切分：128×128, stride=64, 13×18=234 个 patch 位置
- 双训练集策略：Enc-Dec 均衡采样 vs Diff 高分偏向采样

## 下一步方向（基于代码推断）
- Diffusion 模型训练（已有 case_index_diff.csv，待开发）
- 预训练 Encoder 用于外推任务（时序建模）
