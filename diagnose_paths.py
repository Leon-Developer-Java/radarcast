"""
diagnose_paths.py
运行这个脚本，把输出结果发给我，我来判断文件名格式问题。
"""
import os, glob
import pandas as pd

PATCH_DIR = "radar_patches"
CASE_CSV  = "case_index_scored.csv"

print("=" * 60)
print("1. PATCH_DIR actual files (first 10)")
print("=" * 60)
try:
    files = os.listdir(PATCH_DIR)
    print(f"Total files: {len(files)}")
    for f in sorted(files)[:10]:
        print(f"  [{f}]")
except Exception as e:
    print(f"ERROR listing directory: {e}")

print()
print("=" * 60)
print("2. Expected filenames from CSV (first 5 cases, t00 only)")
print("=" * 60)
try:
    df = pd.read_csv(CASE_CSV, dtype=str)
    for _, row in df.head(5).iterrows():
        ri_raw = row["ri"]
        ci_raw = row["ci"]
        ts     = str(int(float(row["t00"])))
        ri_int = int(float(ri_raw))
        ci_int = int(float(ci_raw))

        # all candidate formats
        candidates = [
            f"{ts}_r{ri_raw}_c{ci_raw}.npy",
            f"{ts}_r{ri_int}_c{ci_int}.npy",
            f"{ts}_r{ri_int:03d}_c{ci_int:03d}.npy",
            f"{ts}_r{ri_int:04d}_c{ci_int:04d}.npy",
        ]
        print(f"\n  case_id={row['case_id']}  ri={ri_raw}  ci={ci_raw}  ts={ts}")
        for c in candidates:
            full = os.path.join(PATCH_DIR, c)
            exists = os.path.exists(full)
            print(f"    {'✓ EXISTS' if exists else '✗ missing'}  {c}")
except Exception as e:
    print(f"ERROR reading CSV: {e}")

print()
print("=" * 60)
print("3. Try to match first actual file back to CSV format")
print("=" * 60)
try:
    files = os.listdir(PATCH_DIR)
    if files:
        sample = sorted(files)[0]
        print(f"  Sample file : [{sample}]")
        # strip .npy and split by _r and _c
        base = sample.replace(".npy", "")
        parts = base.split("_r")
        if len(parts) == 2:
            ts_part = parts[0]
            rc_part = parts[1].split("_c")
            if len(rc_part) == 2:
                print(f"  Parsed ts   : [{ts_part}]")
                print(f"  Parsed ri   : [{rc_part[0]}]")
                print(f"  Parsed ci   : [{rc_part[1]}]")
            else:
                print(f"  Could not parse ri/ci from: {parts[1]}")
        else:
            print(f"  Unexpected format, split on '_r' gave: {parts}")
    else:
        print("  No files found in PATCH_DIR")
except Exception as e:
    print(f"ERROR: {e}")