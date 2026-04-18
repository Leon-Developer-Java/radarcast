#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
read_nc.py — NORCN 雷达拼图 NC 文件读取工具
=============================================
用法:
    python read_nc.py                          # 自动读取目录下第一个 .nc 文件
    python read_nc.py path/to/file.nc          # 读取指定文件
    python read_nc.py path/to/file.nc --detail # 同时打印各变量数据统计

    主要要这四个参数：
    base_ref_cor_log（ZH）|base_zdr_cor_log（ZDR）|base_rhv_flt_lin（CC）|base_kdp_lsf_x_lin（KDP）

作者: 资深开发工程师指导示例
"""

import sys
import os
import argparse
from datetime import datetime, timezone

import numpy as np
import netCDF4 as nc


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def find_first_nc(directory: str) -> str | None:
    """在指定目录下找第一个 .nc 文件"""
    for f in sorted(os.listdir(directory)):
        if f.endswith(".nc"):
            return os.path.join(directory, f)
    return None


def format_timestamp(unix_ts: int) -> str:
    """Unix 时间戳 → 可读字符串 (UTC)"""
    try:
        return datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return str(unix_ts)


def data_stats(data: np.ma.MaskedArray) -> dict:
    """计算数组的基本统计信息，忽略无效值"""
    valid = data[~np.ma.getmaskarray(data)]
    if valid.size == 0:
        return {"valid_count": 0}
    return {
        "valid_count": int(valid.size),
        "total_count": int(data.size),
        "valid_ratio": f"{valid.size / data.size * 100:.1f}%",
        "min": float(np.nanmin(valid)),
        "max": float(np.nanmax(valid)),
        "mean": float(np.nanmean(valid)),
        "std": float(np.nanstd(valid)),
    }


def sep(title: str = "", char: str = "─", width: int = 70) -> str:
    """生成分隔线"""
    if title:
        side = (width - len(title) - 2) // 2
        return f"\n{'─' * side} {title} {'─' * (width - side - len(title) - 2)}"
    return "─" * width


# ─────────────────────────────────────────────
# 核心打印函数
# ─────────────────────────────────────────────

def print_nc_info(filepath: str, show_detail: bool = False):
    """
    读取并打印 NC 文件的完整结构信息

    Parameters
    ----------
    filepath    : NC 文件路径
    show_detail : 是否打印各变量的数据统计
    """
    if not os.path.isfile(filepath):
        print(f"[ERROR] 文件不存在: {filepath}")
        sys.exit(1)

    file_size_mb = os.path.getsize(filepath) / 1024 / 1024

    print(sep("文件基本信息"))
    print(f"  路径      : {filepath}")
    print(f"  文件大小  : {file_size_mb:.2f} MB")

    ds = nc.Dataset(filepath, "r")

    # ── 1. 全局属性 ──────────────────────────────
    print(sep("全局属性 (Global Attributes)"))
    for attr_name in ds.ncattrs():
        raw_val = getattr(ds, attr_name)
        # 特殊处理时间戳
        if "time" in attr_name and str(raw_val).isdigit():
            display = f"{raw_val}  →  {format_timestamp(raw_val)}"
        else:
            display = raw_val
        print(f"  {attr_name:<40} : {display}")

    # ── 2. 维度 ──────────────────────────────────
    print(sep("维度 (Dimensions)"))
    print(f"  {'名称':<45} {'大小':>8}  {'无限维'}")
    print(f"  {'─' * 45} {'─' * 8}  {'─' * 6}")
    for dim_name, dim in ds.dimensions.items():
        flag = "✓" if dim.isunlimited() else ""
        print(f"  {dim_name:<45} {len(dim):>8}  {flag}")

    # ── 3. 变量汇总 ──────────────────────────────
    print(sep("变量列表 (Variables)"))
    # 按前缀分组展示
    coord_vars = {k: v for k, v in ds.variables.items() if k.startswith("coordinate")}
    obs_vars   = {k: v for k, v in ds.variables.items() if k.startswith("observation")}

    def _print_var_group(group: dict, group_title: str):
        print(f"\n  ◆ {group_title}")
        print(f"    {'变量名':<45} {'shape':<20} {'dtype':<12} {'_FillValue'}")
        print(f"    {'─' * 45} {'─' * 20} {'─' * 12} {'─' * 12}")
        for vname, vobj in group.items():
            fill = getattr(vobj, "_FillValue", "—")
            print(f"    {vname:<45} {str(vobj.shape):<20} {str(vobj.dtype):<12} {fill}")

    _print_var_group(coord_vars, "坐标变量 (Coordinates)")
    _print_var_group(obs_vars,   "观测/产品变量 (Observations)")

    # ── 4. 雷达站点列表 ──────────────────────────
    print(sep("雷达站点列表"))
    radar_id_var = ds.variables.get("coordinate.radarlist.1.1")
    lon_var      = ds.variables.get("coordinate.radarlist.longitude")
    lat_var      = ds.variables.get("coordinate.radarlist.latitude")
    alt_var      = ds.variables.get("coordinate.radarlist.height")

    if radar_id_var is not None:
        print(f"  {'站号':<12} {'经度':>10} {'纬度':>10} {'海拔(m)':>10}")
        print(f"  {'─' * 12} {'─' * 10} {'─' * 10} {'─' * 10}")
        for i in range(len(radar_id_var)):
            # netCDF4 字符串变量直接返回 Python str，无需 chartostring
            raw = radar_id_var[i]
            sid = raw.strip() if isinstance(raw, str) else str(raw).strip()
            lon = float(lon_var[i]) if lon_var is not None else float("nan")
            lat = float(lat_var[i]) if lat_var is not None else float("nan")
            alt = float(alt_var[i]) if alt_var is not None else float("nan")
            print(f"  {sid:<12} {lon:>10.4f} {lat:>10.4f} {alt:>10.1f}")

    # ── 5. 仰角列表 ──────────────────────────────
    elev_var = ds.variables.get("coordinate.default.3.1")
    if elev_var is not None:
        elevs = elev_var[:]
        print(sep("仰角列表 (Elevation Angles)"))
        elev_strs = [f"{e:.2f}°" for e in elevs]
        # 每行打印 10 个
        for i in range(0, len(elev_strs), 10):
            print("  " + "  ".join(elev_strs[i:i+10]))

    # ── 6. 空间范围 ───────────────────────────────
    lat_coord = ds.variables.get("coordinate.default.3.2")
    lon_coord = ds.variables.get("coordinate.default.3.3")
    if lat_coord is not None and lon_coord is not None:
        lats = lat_coord[:]
        lons = lon_coord[:]
        print(sep("空间坐标范围"))
        print(f"  纬度范围 : {float(lats.min()):.4f}° ~ {float(lats.max()):.4f}°  (共 {len(lats)} 格点)")
        print(f"  经度范围 : {float(lons.min()):.4f}° ~ {float(lons.max()):.4f}°  (共 {len(lons)} 格点)")
        print(f"  纬向分辨率 ≈ {abs(float(lats[1]) - float(lats[0])) * 111:.2f} km/格")
        print(f"  经向分辨率 ≈ {abs(float(lons[1]) - float(lons[0])) * 111:.2f} km/格")

    # ── 7. 关键观测变量统计 (--detail 模式) ──────
    if show_detail:
        print(sep("关键观测变量数据统计 (--detail)"))
        key_vars = [
            ("observation.base_ref_cor_log",   "反射率 Z  (dBZ)"),
            ("observation.base_vel_raw_lin",   "径向速度 V  (m/s)"),
            ("observation.base_zdr_cor_log",   "差分反射率 ZDR  (dB)"),
            ("observation.base_rhv_flt_lin",   "相关系数 RhoHV"),
            ("observation.base_kdp_lsf_x_lin", "比差分相位 KDP  (°/km)"),
            ("observation.prdt_crf_raw_log",   "组合反射率 CRF  (dBZ)"),
            ("observation.prdt_qpe_01h_lin",   "1h 累积降水 QPE  (mm)"),
        ]
        for var_key, label in key_vars:
            v = ds.variables.get(var_key)
            if v is None:
                continue
            data = v[:]
            # 替换 fill value 为 masked
            fv = getattr(v, "_FillValue", None)
            if fv is not None:
                data = np.ma.masked_equal(data, fv)
            stats = data_stats(data)
            print(f"\n  【{label}】  shape={v.shape}")
            for k, val in stats.items():
                print(f"    {k:<15}: {val}")

    ds.close()
    print(sep())
    print("✅ 读取完成\n")


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="读取 NORCN 雷达拼图 NC 文件并打印结构信息",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "filepath",
        nargs="?",
        default=None,
        help="NC 文件路径（省略时自动搜索当前目录）",
    )
    parser.add_argument(
        "--detail", "-d",
        action="store_true",
        help="同时打印各关键变量的数据统计",
    )
    parser.add_argument(
        "--dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="自动搜索的目录（默认为脚本所在目录）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 确定目标文件
    if args.filepath:
        target = args.filepath
    else:
        target = find_first_nc(args.dir)
        if target is None:
            print(f"[ERROR] 在 {args.dir} 下未找到任何 .nc 文件")
            sys.exit(1)
        print(f"[INFO] 自动选取文件: {os.path.basename(target)}\n")

    print_nc_info(target, show_detail=args.detail)


if __name__ == "__main__":
    main()
