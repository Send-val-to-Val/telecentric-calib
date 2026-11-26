# -*- coding: utf-8 -*-
"""
new/ 数据的联合 LM 精化
===============================================================================

在 calibrate_new.py 的分段结果基础上，把以下参数一起放进 LM：

  - 两台相机各 7 个内参（alpha/beta/gamma/k1/k2/u0/v0）
  - R32 修正旋转（3）
  - X/Y 常数轴向量（各 3）
  - Z 正/反行程各自的二次模型：D = v0*x + 0.5*v1*x²（各 6）

目标：每个 group 内所有位姿对的实测三维位移 D 与模型位移一致。
X/Y 用线性模型；Z 用二次模型，因为 new/z 已显示明显非线性和正反差异。

输出：
    new_translation_calibration_lm.json
    new_translation_calibration_lm_report.txt
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import calibrate_new as C
import calibrate_world as W
from reconstruct_world import CameraModel

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
CALIB_JSON = HERE / "calibration_result.json"

SIGMA_DATA_MM = 0.0005
SIGMA_V_REL = 0.005
SIGMA_Z_V1_REL = 0.2
SIGMA_R32_DEG = 0.02


def load_segments():
    """返回 {axis: [segment,...]}；每段含 positions/uv2/uv3。"""
    data = {}
    for axis in "xyz":
        items = C.load_items(axis)
        segs = C.split_segments(items, axis)
        out = []
        for seg in segs:
            obs = []
            for it in seg:
                r_ll, uv_ll, _ = C.detect_image(it["ll"])
                r_lr, uv_lr, _ = C.detect_image(it["lr"])
                obs.append({
                    "pos": float(it["steps"][C.AXIS_KEY[axis]]),
                    "uv2": uv_ll, "uv3": uv_lr,
                    "rms_ll": r_ll, "rms_lr": r_lr,
                })
            out.append(obs)
        data[axis] = out
    return data


def _cam_params(p, cam0, off):
    return W._camera_from_params(p, cam0, off)


def _unpack(p, cam_ll0, cam_lr0, R32_0):
    cam_ll = _cam_params(p, cam_ll0, 0)
    cam_lr = _cam_params(p, cam_lr0, 7)
    R32 = W._rotvec_to_matrix(p[14:17]) @ R32_0
    vx, vy = p[17:20], p[20:23]
    v0f, v1f = p[23:26], p[26:29]
    v0r, v1r = p[29:32], p[32:35]
    return cam_ll, cam_lr, R32, vx, vy, v0f, v1f, v0r, v1r


def _ds_for_segment(seg, cam_ll, cam_lr, R32):
    c20 = W._uv_centroid_mm(seg[0]["uv2"], cam_ll)
    c30 = W._uv_centroid_mm(seg[0]["uv3"], cam_lr)
    out = []
    for o in seg:
        c2 = W._uv_centroid_mm(o["uv2"], cam_ll)
        c3 = W._uv_centroid_mm(o["uv3"], cam_lr)
        D, _ = W._solve_displacement(c2 - c20, c3 - c30, R32)
        out.append(D)
    return np.asarray(out)


def initial_model(segments, cam_ll, cam_lr, R32):
    """由初始相机/R32 的线性+二次拟合给出模型初值。"""
    vx_list, vy_list = [], []
    v0f = v1f = v0r = v1r = None
    for axis in "xyz":
        for seg in segments[axis]:
            pos = np.array([o["pos"] for o in seg])
            x = pos - pos[0]
            Ds = _ds_for_segment(seg, cam_ll, cam_lr, R32)
            A = np.column_stack([np.ones(len(x)), x, x * x])
            coef, *_ = np.linalg.lstsq(A, Ds, rcond=None)
            v0, v1 = coef[1], 2.0 * coef[2]
            if axis == "x":
                vx_list.append(v0)
            elif axis == "y":
                vy_list.append(v0)
            else:
                if pos[-1] >= pos[0]:
                    v0f, v1f = v0, v1
                else:
                    v0r, v1r = v0, v1
    vx = np.mean(vx_list, axis=0) if vx_list else np.zeros(3)
    vy = np.mean(vy_list, axis=0) if vy_list else np.zeros(3)
    if v0f is None:
        v0f = np.array([0.0, 0.0, -6.9e-5]); v1f = np.zeros(3)
    if v0r is None:
        v0r = v0f.copy(); v1r = v1f.copy()
    return vx, vy, v0f, v1f, v0r, v1r


def _residuals(p, segments, cam_ll0, cam_lr0, R32_0, vx0, vy0,
               v0f0, v1f0, v0r0, v1r0):
    cam_ll, cam_lr, R32, vx, vy, v0f, v1f, v0r, v1r = _unpack(
        p, cam_ll0, cam_lr0, R32_0)
    res = []
    for axis in "xyz":
        for seg in segments[axis]:
            pos = np.array([o["pos"] for o in seg])
            x = pos - pos[0]
            Ds = _ds_for_segment(seg, cam_ll, cam_lr, R32)
            forward = pos[-1] >= pos[0]
            for i in range(len(x)):
                for j in range(i + 1, len(x)):
                    d = Ds[j] - Ds[i]
                    dx = x[j] - x[i]
                    if axis == "x":
                        model = vx * dx
                    elif axis == "y":
                        model = vy * dx
                    else:
                        v0, v1 = (v0f, v1f) if forward else (v0r, v1r)
                        model = v0 * dx + 0.5 * v1 * (x[j] ** 2 - x[i] ** 2)
                    res.extend((d - model) / SIGMA_DATA_MM)

    # 相机/ R32 先验（与 calibrate_world 相同）
    pri = []
    for off in (0, 7):
        pri.extend([
            p[off + 0] / W.LM_SIGMA_LOG_SCALE,
            p[off + 1] / W.LM_SIGMA_LOG_SCALE,
            p[off + 2] / W.LM_SIGMA_GAMMA,
            p[off + 3] / W.LM_SIGMA_K1,
            p[off + 4] / W.LM_SIGMA_K2,
            p[off + 5] / W.LM_SIGMA_UV0,
            p[off + 6] / W.LM_SIGMA_UV0,
        ])
    pri.extend(p[14:17] / math.radians(SIGMA_R32_DEG))

    def ax_prior(v, v0):
        s = SIGMA_V_REL * max(float(np.linalg.norm(v0)), 1e-12)
        return (v - v0) / s

    pri.extend(ax_prior(vx, vx0))
    pri.extend(ax_prior(vy, vy0))
    pri.extend(ax_prior(v0f, v0f0))
    pri.extend(ax_prior(v0r, v0r0))
    pri.extend((v1f - v1f0) / (SIGMA_Z_V1_REL *
                               np.maximum(np.abs(v1f0), 1e-10)))
    pri.extend((v1r - v1r0) / (SIGMA_Z_V1_REL *
                               np.maximum(np.abs(v1r0), 1e-10)))
    res.extend(pri)
    return np.asarray(res, dtype=np.float64)


def _summarize(segments, cam_ll, cam_lr, R32, vx, vy,
               v0f, v1f, v0r, v1r):
    out = {}
    for axis in "xyz":
        rows = []
        for seg in segments[axis]:
            pos = np.array([o["pos"] for o in seg])
            x = pos - pos[0]
            Ds = _ds_for_segment(seg, cam_ll, cam_lr, R32)
            forward = pos[-1] >= pos[0]
            errs = []
            for i in range(len(x)):
                for j in range(i + 1, len(x)):
                    d = Ds[j] - Ds[i]
                    dx = x[j] - x[i]
                    if axis == "x":
                        model = vx * dx
                    elif axis == "y":
                        model = vy * dx
                    else:
                        v0, v1 = (v0f, v1f) if forward else (v0r, v1r)
                        model = v0 * dx + 0.5 * v1 * (x[j] ** 2 - x[i] ** 2)
                    errs.append(d - model)
            e = np.asarray(errs)
            rows.append({
                "forward": bool(forward),
                "n_pairs": len(e),
                "rms_mm": float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))),
                "max_mm": float(np.max(np.linalg.norm(e, axis=1))),
            })
        out[axis] = rows
    return out


def main() -> int:
    with open(CALIB_JSON, encoding="utf-8") as f:
        calib = json.load(f)
    cam_ll0 = CameraModel.from_json("c2", calib["cameras"]["c2"])
    cam_lr0 = CameraModel.from_json("c3", calib["cameras"]["c3"])
    R32_0 = np.asarray(calib["stereo"]["R_c2_to_c3"], float)

    print("加载 new/ 并识别...")
    segments = load_segments()
    print("  x 段数", len(segments["x"]), "y", len(segments["y"]),
          "z", len(segments["z"]))

    vx0, vy0, v0f0, v1f0, v0r0, v1r0 = initial_model(
        segments, cam_ll0, cam_lr0, R32_0)

    p0 = np.zeros(35)
    p0[17:20] = vx0
    p0[20:23] = vy0
    p0[23:26] = v0f0
    p0[26:29] = v1f0
    p0[29:32] = v0r0
    p0[32:35] = v1r0

    before = _summarize(segments, cam_ll0, cam_lr0, R32_0,
                        vx0, vy0, v0f0, v1f0, v0r0, v1r0)
    print("初始模型 RMS:")
    for a in "xyz":
        print(" ", a, [round(r["rms_mm"] * 1000, 2) for r in before[a]])

    sol = least_squares(
        _residuals, p0, method="lm", x_scale="jac",
        max_nfev=6000, ftol=1e-12, xtol=1e-12, gtol=1e-12,
        args=(segments, cam_ll0, cam_lr0, R32_0,
              vx0, vy0, v0f0, v1f0, v0r0, v1r0))
    p = sol.x
    cam_ll, cam_lr, R32, vx, vy, v0f, v1f, v0r, v1r = _unpack(
        p, cam_ll0, cam_lr0, R32_0)
    after = _summarize(segments, cam_ll, cam_lr, R32,
                       vx, vy, v0f, v1f, v0r, v1r)

    try:
        sv = np.linalg.svd(sol.jac, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-300 else float("inf")
    except Exception:
        cond = float("nan")

    def step_mm(v):
        return float(np.linalg.norm(v))

    def model_summary(axis):
        if axis == "x":
            return {"v": vx.tolist(), "step_mm": step_mm(vx)}
        if axis == "y":
            return {"v": vy.tolist(), "step_mm": step_mm(vy)}
        return None

    # Z 的有效步长：在每段起/中/末给出 v0 + v1*x
    z_eff = {}
    for seg in segments["z"]:
        pos = np.array([o["pos"] for o in seg])
        x = pos - pos[0]
        forward = pos[-1] >= pos[0]
        v0, v1 = (v0f, v1f) if forward else (v0r, v1r)
        vals = {}
        for name, xx in (("start", x.min()), ("mid", 0.5 * (x.min() + x.max())),
                         ("end", x.max())):
            vals[name] = float(np.linalg.norm(v0 + v1 * xx))
        z_eff["forward" if forward else "reverse"] = vals

    payload = {
        "method": "LM joint: cameras + R32 + X/Y linear + Z quadratic per direction",
        "sigma_data_mm": SIGMA_DATA_MM,
        "condition_number": cond,
        "cameras": {
            "c2": {"alpha": cam_ll.alpha, "beta": cam_ll.beta,
                   "gamma": cam_ll.gamma, "k1": cam_ll.k1, "k2": cam_ll.k2,
                   "u0": cam_ll.u0, "v0": cam_ll.v0},
            "c3": {"alpha": cam_lr.alpha, "beta": cam_lr.beta,
                   "gamma": cam_lr.gamma, "k1": cam_lr.k1, "k2": cam_lr.k2,
                   "u0": cam_lr.u0, "v0": cam_lr.v0},
        },
        "R32": R32.tolist(),
        "x": model_summary("x"),
        "y": model_summary("y"),
        "z": {
            "v0_forward": v0f.tolist(), "v1_forward": v1f.tolist(),
            "v0_reverse": v0r.tolist(), "v1_reverse": v1r.tolist(),
            "effective_step_mm": z_eff,
        },
        "rms_before_mm": before, "rms_after_mm": after,
    }
    out = HERE / "new_translation_calibration_lm.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    lines = ["new 数据联合 LM 精化", "=" * 72,
             f"Jacobian 条件数: {cond:.3e}", "",
             "X: step %.8f mm/步" % step_mm(vx),
             "Y: step %.8f mm/步" % step_mm(vy),
             "Z 正/反二次模型:",
             f"  正向 v0={np.round(v0f, 8).tolist()}, "
             f"v1={np.round(v1f, 10).tolist()}",
             f"  反向 v0={np.round(v0r, 8).tolist()}, "
             f"v1={np.round(v1r, 10).tolist()}",
             "  有效步长 (mm/步): " + json.dumps(z_eff, ensure_ascii=False),
             "",
             "各段 RMS (μm): 初始 -> 精化"]
    for a in "xyz":
        for i, (b, af) in enumerate(zip(before[a], after[a])):
            lines.append(
                f"  {a} 段{i+1}: {b['rms_mm']*1000:.3f} -> "
                f"{af['rms_mm']*1000:.3f}")
    report = HERE / "new_translation_calibration_lm_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nJSON: {out}\n报告: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
