import netCDF4 as nc
import numpy as np
import glob
import os
from multiprocessing import Pool, cpu_count

# 修改为你的nc文件所在目录
NC_DIR = "D:\PHD.雷达外推\data_NORCN"

VARIABLES = [
    "observation.base_ref_cor_log",
    "observation.base_zdr_cor_log",
    "observation.base_rhv_flt_lin",
    "observation.base_kdp_lsf_x_lin",
]
names = ["ZH", "ZDR", "CC", "KDP"]

def process_one_file(fpath):
    result = {}
    try:
        ds = nc.Dataset(fpath, 'r')
        for vname, name in zip(VARIABLES, names):
            # 逐层读取，避免一次性分配132MB
            vmin, vmax = np.inf, -np.inf
            var = ds.variables[vname]
            for lev in range(var.shape[0]):  # 逐层读
                layer = np.ma.filled(var[lev], fill_value=np.nan).astype(np.float32)
                layer[layer == -999] = np.nan
                if np.any(~np.isnan(layer)):
                    vmin = min(vmin, float(np.nanmin(layer)))
                    vmax = max(vmax, float(np.nanmax(layer)))
            result[name] = (vmin, vmax)
        ds.close()
        print(f"完成: {os.path.basename(fpath)}")
    except Exception as e:
        print(f"失败: {os.path.basename(fpath)}, 原因: {e}")
    return result

if __name__ == "__main__":
    nc_files = glob.glob(os.path.join(NC_DIR, "*.nc"))
    print(f"找到 {len(nc_files)} 个nc文件")

    # 限制进程数为4，避免内存溢出和HDF冲突
    n_workers = min(16, len(nc_files))
    print(f"使用 {n_workers} 核并行")

    with Pool(processes=n_workers) as pool:
        results = pool.map(process_one_file, nc_files)

    global_min = {name: np.inf  for name in names}
    global_max = {name: -np.inf for name in names}

    for r in results:
        for name in names:
            if name in r:
                global_min[name] = min(global_min[name], r[name][0])
                global_max[name] = max(global_max[name], r[name][1])

    print("\n=== 全局min/max统计结果 ===")
    for name in names:
        print(f"{name}: min={global_min[name]:.3f}, max={global_max[name]:.3f}")