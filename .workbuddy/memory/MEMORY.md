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
2. **`remake_selected_ncfiles.py`** — 从 ranking 重新筛选（阈值调为 0.35）
3. **`estimate_rom.py`** — 统计 ranking 中不同阈值下的文件数量和存储估算
4. **`min_max_value.py`** — 统计所有 NC 文件中四个变量的全局 min/max
5. **`process_nc.py`** — NC → npy 切片
6. **`check_npy.py`** — 可视化验证 NC→npy 切片正确性

### Phase 2: Case 索引构建与评分
7. **`make_case_index_csv.py`** — 构建时间序列 case 索引
8. **`score.py`** — 为每个小 case 打分
9. **`filter_frames.py`** — 帧级信号扫描
10. **`balance_dataset.py`** — 为两个任务生成均衡训练集

### Phase 3: 模型架构（model/）
11. **`model/encoder.py`** — RadarEncoder (B,4,30,128,128) → (B,128,30,32,32)
12. **`model/decoder.py`** — RadarDecoder (B,128,30,32,32) → (B,4,30,128,128)
13. **`model/loss.py`** — RadarLoss（信号感知复合损失）

### Phase 4: 训练与推理
14. **`train_enc_dec.py`** — Encoder-Decoder 自编码器训练
15. **`fast_train_enc_dec.py`** — 快速测试脚本
16. **`infer_enc_dec.py`** — 推理与可视化

### Phase 5: 扩散模型 (Latent Diffusion for Radar Forecasting)
17. **`train_diff.py`** — v1: 6→30帧, static concat条件, UNet+TemporalXfm+Decoder可训练
18. **`train_diff_v2.py`** — v2: 6→30帧, cross-attention条件, UNet+TemporalXfm可训练, Decoder冻结
19. **`train_diff_v3.py`** — v3: 6→6帧, channel-wise concat past_zfold, 纯UNet可训练, 滑窗增强

## 数据归一化参数
| 变量 | 原始范围 | 归一化公式 |
|------|----------|-----------|
| ZH | [-10, 75] dBZ | clip → (x-(-10))/(75-(-10)) |
| ZDR | [-4, 6] dB | clip → (x-(-4))/(6-(-4)) |
| CC | [0, 1] | clip → x/1 |
| KDP | [-2, 12] °/km | clip → (x-(-2))/(12-(-2)) |

## 技术环境
- Python 3.12.7，PyTorch, netCDF4 1.7.3, numpy, pandas, matplotlib
- 工作目录：`D:/PHD.雷达外推/data_NORCN_codex/`
- 服务器 GPU: RTX 2080 Ti (11GB, GPU0) + RTX A6000 (49GB, GPU1)

## 关键设计决策
- 稀疏数据"零解崩塌"：通过 signal_alpha=20 加权 + 两级数据过滤解决
- 3D 卷积策略：Z 维 fold 进 batch 做 2D → VerticalConv 做 1D → Fusion3D 做 3D
- Patch 切分：128×128, stride=64, 13×18=234 个 patch 位置
- 双训练集策略：Enc-Dec 均衡采样 vs Diff 高分偏向采样

## 扩散模型设计要点 (v1/v2/v3)
- 冻结预训练 RadarEncoder 作为特征提取器
- Zv(30层高度) fold into batch, Conv3D的D维=时间
- v3使用channel-wise concat条件注入(STLDM/PreDiff文献支持)
- v3使用滑动窗口(window=12, stride=6)数据增强, 36帧→5个sub-case
- 条件消融诊断(zero/shuffle/normal)验证条件利用情况

## 相关文献参考
- STLDM (TMLR 2025): Channel concat + Translator + Latent Diffusion, 与v3设计最相似
- PreDiff (NeurIPS 2023): Channel concat + Knowledge Alignment + Earthformer-UNet
- DiffCast (CVPR 2024): 确定性预测 + 残差扩散, 像素空间
- MCVD (ICML 2022): Channel concat / SPADE, 2D UNet for video
- Video Diffusion Models (Ho 2022): 3D UNet + Space-Time Factored Attention
- SVD (2023): 冻结预训练VAE + 时序扩散, temporal conv
- GenCast (Nature 2024): Graph Transformer + Diffusion, Concat初始态
- Pangu-Weather (Nature 2023): 3D Earth-Specific Transformer
