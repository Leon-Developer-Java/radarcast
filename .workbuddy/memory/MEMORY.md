# MEMORY.md — 项目长期记忆

## 项目背景
- **数据集**：NORCN 雷达组网拼图（中国气象科学研究院出品）
- **格式**：NetCDF4，版本 3.0，生产者 wuchong@cma.gov.cn
- **时间分辨率**：6 分钟/帧
- **空间范围**：110°E–124°E, 34°N–42.5°N（华北/华东区域）
- **空间分辨率**：约 1 km，格点 944(纬) × 1221(经)
- **仰角层数**：30 层
- **雷达站点数**：37 个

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

## 已创建工具脚本
- `read_nc.py`：读取任意 NC 文件并打印完整结构及数据统计

## 技术环境
- Python 3.12.7，netCDF4 1.7.3，numpy 已安装
- 工作目录：`d:\PHD.雷达外推\data_NORCN\`
