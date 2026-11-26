# -*- coding: utf-8 -*-
"""
用 new/ 里的补测数据（双向、全行程）标定三轴平移台
===============================================================================

数据布局：
    new/x/<编号>/{LL.png, LR.png, data.json}
    new/y/...
    new/z/...

- 编号文件夹里的 data.json 记录当前 X/Y/Z/1380_1/1380_2 步数；
  同一组内相邻位置对应轴相差 100 步，正反两段都有。
- 本脚本按 data.json 的**实际电机步数**（不是文件名序号）拟合位移，
  因此能正确处理反向段和不连续的换向点。
- 识别默认使用 Gaussian 背景归一化（σ=25）；失败时回退原图和
  preprocess_captures 的几组预设。

输出：
    new_translation_calibration.json
    new_translation_calibration_report.txt
    new_translation_calibration.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

import core
import calibrate_axis as A
import calibrate_world as W
import preprocess_captures as P
from reconstruct_world import CameraModel

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
NEW_DIR = HERE / "new"
CALIB_JSON = HERE / "calibration_result.json"
OLD_WORLD = HERE / "world_calibration_result.json"

BOARD = core.BoardSpec(7, 7, 0.125)
OPTS = core.CalibOptions(
    board_nx=7, board_ny=7, pitch_mm=0.125, z_shift_mm=0.0,
    pixel_size_mm=0.00375, dot_min_circularity=0.55,
    dot_min_axis_ratio=0.35, order_rms_max_px=3.0,
    homography_rms_max_px=3.0, skip_bad_images=True,
    min_images=2, lm_verbose=False)

AXIS_KEY = {"x": "X", "y": "Y", "z": "Z"}


def _variants(gray):
    yield "norm25", A.normalize_gray(gray)
    yield "raw", gray
    yield "pre_bg10", P.process(
        gray, bg_sigma=10, sharpen_sigma=0.8, amount=1.0,
        use_normalize=True, threshold="otsu", fixed_thresh=128,
        use_close=False)
    yield "pre_bg25", P.process(
        gray, bg_sigma=25, sharpen_sigma=1.5, amount=1.0,
        use_normalize=True, threshold="otsu", fixed_thresh=128,
        use_close=True)


_cache = {}


def detect_image(path: Path):
    """返回 (49x2 像素点, 网格 RMS, 使用的预处理名)。"""
    key = str(path)
    if key in _cache:
        return _cache[key]
    # 项目路径含中文，cv2.imread 在 Windows 上会失败，用 imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"无法读取图片: {path}")
    best = None
    for name, img in _variants(gray):
        try:
            pts, _b, _info, rms = core.detect_dots(img, BOARD, OPTS)
        except Exception:
            continue
        if len(pts) != 49:
            continue
        if best is None or rms < best[0]:
            best = (float(rms), np.asarray(pts, float), name)
        if best[0] < 1.0:
            break
    if best is None:
        raise RuntimeError(f"49 点识别失败: {path}")
    _cache[key] = best
    return best[0], best[1], best[2]


def _numeric_dirs(root: Path):
    ds = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(ds, key=lambda p: int(p.name))


def load_items(axis: str):
    items = []
    for d in _numeric_dirs(NEW_DIR / axis):
        jf = d / "data.json"
        if not jf.exists():
            continue
        steps = json.loads(jf.read_text(encoding="utf-8"))
        ll, lr = d / "LL.png", d / "LR.png"
        if not (ll.exists() and lr.exists()):
            continue
        items.append({"folder": d.name, "dir": d, "steps": steps,
                      "ll": ll, "lr": lr})
    return items


def split_segments(items, axis: str):
    """按移动方向/其余轴是否保持不变切段。"""
    key = AXIS_KEY[axis]
    if not items:
        return []
    segs = [[items[0]]]
    for a, b in zip(items, items[1:]):
        d = b["steps"][key] - a["steps"][key]
        others_same = all(
            abs(b["steps"][k] - a["steps"][k]) <= 5
            for k in "XYZ" if k != key)
        cur = segs[-1]
        same_dir = True
        if len(cur) >= 2:
            d0 = cur[-1]["steps"][key] - cur[-2]["steps"][key]
            same_dir = (d == 0 or d0 == 0 or (d > 0) == (d0 > 0))
        if others_same and d != 0 and same_dir:
            cur.append(b)
        else:
            segs.append([b])
    return [s for s in segs if len(s) >= 2]


def analyze_segment(seg, axis: str, cam_ll, cam_lr, R32):
    key = AXIS_KEY[axis]
    obs = []
    skipped = []
    for it in seg:
        try:
            rms_ll, uv_ll, var_ll = detect_image(it["ll"])
            rms_lr, uv_lr, var_lr = detect_image(it["lr"])
            c2 = W.to_cam_mm(cam_ll, uv_ll).mean(axis=0)
            c3 = W.to_cam_mm(cam_lr, uv_lr).mean(axis=0)
        except Exception as exc:
            skipped.append(f"{it['folder']}: {exc}")
            continue
        obs.append({"item": it, "c2": c2, "c3": c3,
                    "rms_ll": rms_ll, "rms_lr": rms_lr,
                    "variant_ll": var_ll, "variant_lr": var_lr})
    if len(obs) < 2:
        return None
    c20, c30 = obs[0]["c2"], obs[0]["c3"]
    positions, D, residuals = [], [], []
    for o in obs:
        Dv, res = W._solve_displacement(o["c2"] - c20, o["c3"] - c30, R32)
        positions.append(o["item"]["steps"][key])
        D.append(Dv)
        residuals.append(res)
    positions = np.asarray(positions, float)
    D = np.asarray(D, float)
    p0, v, line_rms = W._fit_line(positions, D)
    step_mm = float(np.linalg.norm(v))
    direction = v / step_mm if step_mm > 0 else v

    # 二次项：检查全行程非线性
    s0 = positions - positions.mean()
    A2 = np.column_stack([np.ones(len(s0)), s0, s0 ** 2])
    coef2, *_ = np.linalg.lstsq(A2, D, rcond=None)
    pred2 = A2 @ coef2
    quad_rms = float(np.sqrt(np.mean(np.sum((D - pred2) ** 2, axis=1))))
    quad_coef = coef2[2]

    return {
        "axis": axis,
        "folder_start": seg[0]["folder"],
        "folder_end": seg[-1]["folder"],
        "n": len(obs),
        "positions": positions.tolist(),
        "step_mm": step_mm,
        "direction": direction.tolist(),
        "line_rms_mm": line_rms,
        "quad_rms_mm": quad_rms,
        "quad_coef_mm_per_step2": quad_coef.tolist(),
        "stereo_residual_mean_mm": float(np.mean(residuals)),
        "stereo_residual_max_mm": float(np.max(residuals)),
        "detect_rms_ll_mean": float(np.mean([o["rms_ll"] for o in obs])),
        "detect_rms_lr_mean": float(np.mean([o["rms_lr"] for o in obs])),
        "skipped": skipped,
        "D": D,
    }


def _interval_displacements(seg):
    """同一段内相邻位置之间的位移（统一成“低位置 -> 高位置”的方向）。"""
    pos = np.asarray(seg["positions"], float)
    D = np.asarray(seg["D"], float)
    out = {}
    for i in range(len(pos) - 1):
        a, b = float(pos[i]), float(pos[i + 1])
        key = (min(a, b), max(a, b))
        if a < b:
            d = D[i + 1] - D[i]
        else:
            d = D[i] - D[i + 1]
        out[key] = d
    return out


def backlash_result(seg_fwd, seg_rev):
    """
    正反行程在**同一段位置区间**上的位移差。

    不用绝对位置比较（两段各自以第一张为参考，直接比会差一个
    参考点平移），而是比较同一对位置在高/低两个方向的位移。
    """
    if seg_fwd is None or seg_rev is None:
        return None
    f = _interval_displacements(seg_fwd)
    r = _interval_displacements(seg_rev)
    keys = sorted(set(f) & set(r))
    if not keys:
        return None
    diff = np.array([f[k] - r[k] for k in keys])
    direction = np.asarray(seg_fwd["direction"])
    along = diff @ direction
    norm = np.linalg.norm(diff, axis=1)
    step_mm = seg_fwd["step_mm"]
    return {
        "n_intervals": len(keys),
        "position_min": float(keys[0][0]),
        "position_max": float(keys[-1][1]),
        "mean_mm": float(np.mean(norm)),
        "max_mm": float(np.max(norm)),
        "mean_along_um": float(np.mean(along) * 1000),
        "max_along_um": float(np.max(np.abs(along)) * 1000),
        "mean_steps": float(np.mean(along) / step_mm) if step_mm > 0 else None,
        "max_steps": float(np.max(np.abs(along)) / step_mm) if step_mm > 0 else None,
    }


def main() -> int:
    with open(CALIB_JSON, encoding="utf-8") as f:
        calib = json.load(f)
    cameras = calib["cameras"]
    cam_ll = CameraModel.from_json("c2", cameras["c2"])
    cam_lr = CameraModel.from_json("c3", cameras["c3"])
    R32 = np.asarray(calib["stereo"]["R_c2_to_c3"], float)

    old = json.loads(OLD_WORLD.read_text(encoding="utf-8"))
    old_steps = {a: old["axes"][a]["step_mm_per_step"] for a in "xyz"}

    result = {"source": "new", "axes": {}}
    plot_data = {}
    print("new 数据三轴平移标定")
    print("=" * 72)

    for axis in "xyz":
        items = load_items(axis)
        segs = split_segments(items, axis)
        print(f"\n轴 {axis}: {len(items)} 个位置，切成 {len(segs)} 段")
        analyzed = []
        for seg in segs:
            r = analyze_segment(seg, axis, cam_ll, cam_lr, R32)
            if r is None:
                continue
            analyzed.append(r)
            print(f"  {r['folder_start']}–{r['folder_end']}: n={r['n']}, "
                  f"step={r['step_mm']:.8f} mm/步, "
                  f"方向={np.round(r['direction'], 4).tolist()}, "
                  f"线性 RMS={r['line_rms_mm']*1000:.2f} μm, "
                  f"二次 RMS={r['quad_rms_mm']*1000:.2f} μm, "
                  f"二次项={np.round(np.array(r['quad_coef_mm_per_step2'])*1e6, 4).tolist()} nm/步²")
            if r["skipped"]:
                print(f"    跳过 {len(r['skipped'])} 个位置")

        plot_data[axis] = [
            (np.asarray(r["positions"]), r["D"], np.asarray(r["direction"]),
             f"{r['folder_start']}–{r['folder_end']}")
            for r in analyzed]
        axis_out = {"axis": axis, "segments": [],
                    "old_step_mm_per_step": old_steps[axis]}
        for r in analyzed:
            row = {k: v for k, v in r.items() if k != "D"}
            row["step_ratio_to_old"] = (
                r["step_mm"] / old_steps[axis] if old_steps[axis] else None)
            axis_out["segments"].append(row)
        if len(analyzed) >= 2:
            h = backlash_result(analyzed[0], analyzed[1])
            axis_out["forward_reverse"] = {
                "scale_diff_pct": (
                    (analyzed[0]["step_mm"] / analyzed[1]["step_mm"] - 1) * 100
                    if analyzed[1]["step_mm"] else None),
                "direction_angle_deg": float(np.degrees(np.arccos(
                    np.clip(np.dot(analyzed[0]["direction"],
                                   analyzed[1]["direction"]), -1, 1)))),
                "interval_backlash": h,
            }
            if h:
                print(f"  正反行程: 尺度差 {axis_out['forward_reverse']['scale_diff_pct']:+.3f}%, "
                      f"方向差 {axis_out['forward_reverse']['direction_angle_deg']:.4f}°, "
                      f"每100步正反差平均 {h['mean_mm']*1000:.2f} μm / "
                      f"{h['mean_steps']:.2f} 步, "
                      f"最大 {h['max_mm']*1000:.2f} μm / "
                      f"{h['max_steps']:.2f} 步")
        result["axes"][axis] = axis_out

    out_json = HERE / "new_translation_calibration.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # 报告
    z_steps = [it["steps"]["Z"] for it in load_items("z")]
    pivot_z = []
    for d in sorted((HERE / "captures_axis").iterdir()):
        jf = d / "data.json"
        if d.is_dir() and jf.exists():
            pivot_z.append(json.loads(jf.read_text(encoding="utf-8"))["Z"])
    lines = [
        "new 数据三轴平移标定", "=" * 72,
        "注: 各段位移以该段第一张为参考；图中正反线段的上下平移不是回差，",
        "    回差按同一位置区间的正反差统计。",
        f"new/z 的 Z 范围: {min(z_steps)} .. {max(z_steps)} 步",
    ]
    if pivot_z:
        lines.append(
            f"枢轴数据 Z 范围: {min(pivot_z)} .. {max(pivot_z)} 步"
            + ("  [警告] 两者不重叠，new/z 的 Z 标定不能直接外推到枢轴范围"
               if max(z_steps) < min(pivot_z) or min(z_steps) > max(pivot_z)
               else ""))
    lines.append("")
    for axis in "xyz":
        a = result["axes"][axis]
        lines.append(f"轴 {axis}（旧标定 {a['old_step_mm_per_step']:.8f} mm/步）")
        for s in a["segments"]:
            lines.append(
                f"  {s['folder_start']}–{s['folder_end']}: "
                f"{s['step_mm']:.8f} mm/步 "
                f"(旧值×{s['step_ratio_to_old']:.4f}), "
                f"线性 RMS {s['line_rms_mm']*1000:.2f} μm, "
                f"二次 RMS {s['quad_rms_mm']*1000:.2f} μm")
        fr = a.get("forward_reverse")
        if fr:
            lines.append(
                f"  正反: 尺度差 {fr['scale_diff_pct']:+.3f}%, "
                f"方向差 {fr['direction_angle_deg']:.4f}°")
            h = fr.get("interval_backlash")
            if h:
                lines.append(
                    f"  回差: 平均 {h['mean_mm']*1000:.2f} μm "
                    f"({h['mean_steps']:.2f} 步), "
                    f"最大 {h['max_mm']*1000:.2f} μm "
                    f"({h['max_steps']:.2f} 步)")
        lines.append("")
    report = HERE / "new_translation_calibration_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 三轴位移 vs 电机位置（正反段）
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=False)
        for ax, axis in zip(axes, "xyz"):
            for positions, D, direction, label in plot_data.get(axis, []):
                proj = (D @ direction) * 1000.0
                ax.plot(positions, proj, "o-", ms=4, lw=1.2,
                        label=label)
                # 线性拟合线
                p0, v, _ = W._fit_line(positions, D)
                s_fit = np.array([positions.min(), positions.max()])
                if np.linalg.norm(v) > 0:
                    d_fit = p0[None, :] + s_fit[:, None] * v
                    ax.plot(s_fit, d_fit @ direction * 1000.0,
                            "--", lw=1.0)
            ax.set_ylabel(f"{axis.upper()} 沿轴位移 (μm)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[-1].set_xlabel("电机位置 (step)")
        fig.suptitle("new 数据：三轴位移随电机位置的变化（正反段）")
        fig.tight_layout()
        png = HERE / "new_translation_calibration.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print(f"图  : {png}")
    except Exception as exc:
        print(f"[提示] 绘图失败: {exc}")

    print(f"\nJSON: {out_json}")
    print(f"报告: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
