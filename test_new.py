# -*- coding: utf-8 -*-
"""
用新标定参数（已写入 solve_steps_cpp 的 DLL）测试 new/ 数据
===============================================================================

对 new/x、new/y、new/z 每个轴：
  - 以该轴第一个有效位置为参考；
  - 调用 C++ 求解器得到每个位置的“回原点步数”；
  - 输出相对第一张的 Δx/Δy/Δz（求解器步数差）；
  - 同时给出对应的电机位移估计 -Δ（与 data.json 记录比较）。

注意：
  - new/ 的 LL 原图直接识别会失败，这里统一用 Gaussian 背景归一化
    （preprocess_captures 同类处理）后再送入求解器。
  - 每个位置相互独立，调用前 reset_roi() / reset_kalman() 并关闭卡尔曼。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import calibrate_axis as A
from solve_steps_cpp import (
    solve_steps, reset_roi, reset_kalman, set_kalman_enabled,
    library_path)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
NEW = HERE / "new"
AXES = ("x", "y", "z")


def read_gray(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return A.normalize_gray(gray)


def numeric_dirs(axis: str):
    ds = [p for p in (NEW / axis).iterdir()
          if p.is_dir() and p.name.isdigit()]
    return sorted(ds, key=lambda p: int(p.name))


def main() -> int:
    print(f"DLL: {library_path()}")
    set_kalman_enabled(False)

    results = {}
    for axis in AXES:
        rows = []
        for d in numeric_dirs(axis):
            jf = d / "data.json"
            ll, lr = d / "LL.png", d / "LR.png"
            if not (jf.exists() and ll.exists() and lr.exists()):
                continue
            rec = json.loads(jf.read_text(encoding="utf-8"))
            try:
                reset_roi()
                reset_kalman()
                steps = solve_steps(read_gray(ll), read_gray(lr))
            except Exception as exc:
                print(f"[跳过] {axis}/{d.name}: {exc}")
                rows.append({"folder": d.name, "recorded": rec,
                             "steps": None, "error": str(exc)})
                continue
            rows.append({"folder": d.name, "recorded": rec,
                         "steps": steps, "error": None})
        results[axis] = rows

    out_rows = []
    print()
    for axis in AXES:
        rows = results[axis]
        valid = [r for r in rows if r["steps"] is not None]
        if not valid:
            print(f"轴 {axis}: 没有成功识别的图片")
            continue
        ref = valid[0]
        ref_steps = ref["steps"]
        ref_rec = ref["recorded"]
        print("=" * 78)
        print(f"轴 {axis}: 参考 new/{axis}/{ref['folder']}")
        print(f"  {'folder':>6}  {'记录ΔX':>7} {'ΔY':>7} {'ΔZ':>7}   "
              f"{'求解Δx':>7} {'Δy':>7} {'Δz':>7}   "
              f"{'电机估Δx':>8} {'Δy':>7} {'Δz':>7}")
        errs = []
        for r in rows:
            if r["steps"] is None:
                continue
            ds = {k: r["steps"][k] - ref_steps[k] for k in "xyz"}
            # 求解器给的是“回原点步数”，电机位移估计取负
            est = {k: -ds[k] for k in "xyz"}
            dr = {k: r["recorded"][k.upper()] - ref_rec[k.upper()]
                  for k in "xyz"}
            err = {k: est[k] - dr[k] for k in "xyz"}
            errs.append(err)
            print(f"  {r['folder']:>6}  {dr['x']:>7} {dr['y']:>7} "
                  f"{dr['z']:>7}   {ds['x']:>7} {ds['y']:>7} "
                  f"{ds['z']:>7}   {est['x']:>8} {est['y']:>7} "
                  f"{est['z']:>7}")
            out_rows.append({
                "axis": axis, "folder": r["folder"],
                "recorded_X": r["recorded"]["X"],
                "recorded_Y": r["recorded"]["Y"],
                "recorded_Z": r["recorded"]["Z"],
                "recorded_dx": dr["x"], "recorded_dy": dr["y"],
                "recorded_dz": dr["z"],
                "solver_steps_x": r["steps"]["x"],
                "solver_steps_y": r["steps"]["y"],
                "solver_steps_z": r["steps"]["z"],
                "solver_dx": ds["x"], "solver_dy": ds["y"],
                "solver_dz": ds["z"],
                "motor_est_dx": est["x"], "motor_est_dy": est["y"],
                "motor_est_dz": est["z"],
                "err_x": err["x"], "err_y": err["y"], "err_z": err["z"],
            })
        if errs:
            E = np.array([[e[k] for k in "xyz"] for e in errs])
            print(f"  误差 RMS (步): x={np.sqrt((E[:,0]**2).mean()):.2f}, "
                  f"y={np.sqrt((E[:,1]**2).mean()):.2f}, "
                  f"z={np.sqrt((E[:,2]**2).mean()):.2f}; "
                  f"最大 |误差|: {np.round(np.abs(E).max(axis=0), 1).tolist()}")

    csv_path = HERE / "new_test_delta.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print()
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
