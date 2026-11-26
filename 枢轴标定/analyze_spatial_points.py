# -*- coding: utf-8 -*-
"""
枢轴标定结果整理 + 原图反算空间点等轴测三维图
===============================================================================

读取 captures_axis 的原始照片，按 calibrate_axis.py 的同一套流程
（49 点检测 -> 网格编号 -> 双目三维重建 -> 平面基底）得到每个姿态下
49 个圆点的空间坐标，然后：

  1. 保存全部空间点（spatial_points.csv）和板中心（board_centers.csv）；
  2. 汇总标定结果（杆长、俯仰/偏航步数-角度、两轴夹角、各项 RMS）
     到 calibration_summary.json / .txt；
  3. 画等轴测三维图：21 个姿态、21×49 个空间点，
     按偏航步数着色，按俯仰档位区分标记。

原版程序备份在 backup/calibrate_axis_原版.py。
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import calibrate_axis as C  # noqa: E402  原版流程的函数

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPORT = HERE / "axis_calibration_result.json"


# ============================================================================
# 1. 按原流程反算空间点
# ============================================================================

def reconstruct():
    folders = sorted((p for p in C.CAPTURE_DIR.iterdir() if p.is_dir()),
                     key=lambda p: int(p.name))
    records, px = [], {"LL": [], "LR": []}
    for folder in folders:
        records.append({"folder": folder.name,
                        **json.loads((folder / "data.json")
                                     .read_text(encoding="utf-8"))})
        px["LL"].append(C.detect_points(folder / "LL.png"))
        px["LR"].append(C.detect_points(folder / "LR.png"))
    print(f"检测完成: {len(folders)} 组 x 2 相机")

    ref = next(i for i, r in enumerate(records)
               if r["1380_1"] == 0 and r["1380_2"] == 0)
    ref_px = {c: C.order_grid(px[c][ref])[0] for c in ("LL", "LR")}

    mm = {"LL": [], "LR": []}
    for i in range(len(records)):
        mm["LL"].append(C.to_camera_mm(
            C.match_to_reference(px["LL"][i], ref_px["LL"]),
            C.CALIB.ll_camera))
        mm["LR"].append(C.to_camera_mm(
            C.match_to_reference(px["LR"][i], ref_px["LR"]),
            C.CALIB.lr_camera))

    best_perm, best_rms = None, np.inf
    for perm in C.d4_permutations(C.BOARD.nx):
        rs = [C.stereo_residual(mm["LL"][ref][j], mm["LR"][ref][perm[j]])
              for j in range(C.BOARD.n_points)]
        rms = float(np.sqrt(np.mean(np.square(rs))))
        if rms < best_rms:
            best_perm, best_rms = perm, rms

    clouds, centers, plane_rms = [], [], []
    for i in range(len(records)):
        P3 = np.array([
            C.stereo_camera2(mm["LL"][i][j], mm["LR"][i][best_perm[j]])
            for j in range(C.BOARD.n_points)])
        O, B, rms = C.fit_board_pose(P3)
        center = O + ((C.BOARD.nx - 1) * C.BOARD.pitch_mm / 2
                      * (B[:, 0] + B[:, 1]))
        clouds.append(P3)
        centers.append(center)
        plane_rms.append(rms)

    return records, clouds, np.array(centers), np.array(plane_rms), \
        int(best_perm[0]), best_rms, ref


# ============================================================================
# 2. 汇总结果
# ============================================================================

def build_summary(records, centers, plane_rms, stereo_um, ref):
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    pivot = rep["pivot"]
    yaw, pitch, angle = rep["yaw"], rep["pitch"], rep["angle_fit"]
    quality = rep["quality"]
    per = {p["folder"]: p for p in rep["per_capture"]}
    pivot_res = [per[r["folder"]]["pivot_residual_mm"]
                 for r in records if r["folder"] in per]

    mean_center = centers.mean(axis=0)
    center_rms = float(np.sqrt(np.mean(
        np.sum((centers - mean_center) ** 2, axis=1))))

    # 板中心转到世界坐标系（与 solve_steps 一致：P_world = W·(P_cam2 - origin)）
    frame = json.loads(
        (ROOT / "world_calibration_result.json")
        .read_text(encoding="utf-8"))["frame"]
    W = np.array(frame["world_from_camera_raw"], dtype=float)
    origin = np.array(frame["origin_camera_mm"], dtype=float)
    centers_world_um = (W @ (centers - origin).T).T * 1000.0
    world_mean = centers_world_um.mean(axis=0)
    world_rms = float(np.sqrt(np.mean(
        np.sum((centers_world_um - world_mean) ** 2, axis=1))))

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "captures_axis",
        "reference_capture": rep["reference_capture"],
        "n_poses": len(records),
        "n_spatial_points": len(records) * C.BOARD.n_points,
        "rod_length_mm": pivot["rod_length_mm"],
        "rod_length_sigma_mm": pivot["rod_length_sigma_mm"],
        "rod_vector_camera2_mm": pivot["rod_vector_camera2_mm"],
        "yaw": {
            "id": yaw["id"],
            "steps_per_deg": yaw["steps_per_deg"],
            "deg_per_step": yaw["deg_per_step"],
            "steps_per_rev": yaw["steps_per_rev"],
            "axis_camera2": yaw["axis_camera2"],
        },
        "pitch": {
            "id": pitch["id"],
            "steps_per_deg": pitch["steps_per_deg"],
            "deg_per_step": pitch["deg_per_step"],
            "steps_per_rev": pitch["steps_per_rev"],
            "axis_camera2": pitch["axis_camera2"],
        },
        "yaw_pitch_axis_angle_deg": angle["yaw_pitch_axis_angle_deg"],
        "rms": {
            "pivot_mm": pivot["residual_rms_mm"],
            "pivot_max_mm": pivot["residual_max_mm"],
            "yaw_only_rod_length_mm": pivot["yaw_only_rod_length_mm"],
            "yaw_only_rod_length_sigma_mm":
                pivot["yaw_only_rod_length_sigma_mm"],
            "yaw_only_rms_mm": quality["yaw_only_rms_mm"],
            "angle_fit_deg": angle["rms_deg"],
            "plane_rms_mean_mm": float(np.mean(plane_rms)),
            "plane_rms_max_mm": float(np.max(plane_rms)),
            "pivot_residual_mean_mm":
                float(np.mean(pivot_res)) if pivot_res else None,
            "pivot_residual_max_mm":
                float(np.max(pivot_res)) if pivot_res else None,
            "stereo_reprojection_um": stereo_um,
        },
        "board_center_mean_camera2_mm": mean_center.tolist(),
        "board_center_scatter_rms_mm": center_rms,
        "world_frame": "world_from_camera_raw (与 solve_steps 一致)",
        "board_center_mean_world_um": world_mean.tolist(),
        "board_center_scatter_rms_world_um": world_rms,
        "per_capture": [
            {
                "folder": r["folder"],
                "yaw_steps": r["1380_1"],
                "pitch_steps": r["1380_2"],
                "board_center_camera2_mm": centers[i].tolist(),
                "plane_rms_mm": float(plane_rms[i]),
                "pivot_residual_mm":
                    per[r["folder"]]["pivot_residual_mm"]
                    if r["folder"] in per else None,
            }
            for i, r in enumerate(records)
        ],
    }
    return summary, rep


def summary_text(s):
    r = s["rms"]
    lines = [
        "五自由度平台枢轴（RCM）标定结果",
        "=" * 52,
        f"数据: captures_axis，{s['n_poses']} 个姿态，"
        f"{s['n_spatial_points']} 个空间点",
        f"参考姿态: 文件夹 {s['reference_capture']} (yaw=0, pitch=0)",
        "",
        f"杆长 |v|            : {s['rod_length_mm']:.3f} ± "
        f"{s['rod_length_sigma_mm']:.3f} mm",
        f"杆向量 (LL 相机系)  : "
        f"{np.round(s['rod_vector_camera2_mm'], 3).tolist()} mm",
        "",
        "步数-角度",
        f"  偏航 1380_1       : {s['yaw']['deg_per_step']:.7f} °/步  "
        f"({s['yaw']['steps_per_deg']:.2f} 步/°)",
        f"  俯仰 1380_2       : {s['pitch']['deg_per_step']:.7f} °/步  "
        f"({s['pitch']['steps_per_deg']:.2f} 步/°)",
        f"  俯仰-偏航轴夹角   : {s['yaw_pitch_axis_angle_deg']:.3f} °",
        "",
        "误差",
        f"  枢轴残差 RMS      : {r['pivot_mm']:.4f} mm "
        f"(max {r['pivot_max_mm']:.4f})",
        f"  仅 pitch=0 姿态   : {r['yaw_only_rod_length_mm']:.2f} mm, "
        f"RMS {r['yaw_only_rms_mm']:.4f} mm",
        f"  角度拟合 RMS      : {r['angle_fit_deg']:.4f} °",
        f"  板平面拟合 RMS    : 平均 {r['plane_rms_mean_mm'] * 1000:.2f} μm, "
        f"最大 {r['plane_rms_max_mm'] * 1000:.2f} μm",
        f"  双目重投影残差    : {r['stereo_reprojection_um']:.1f} μm",
        "",
        f"板中心均值 (相机系) : {np.round(s['board_center_mean_camera2_mm'], 4).tolist()} mm",
        f"板中心散布 RMS      : {s['board_center_scatter_rms_mm'] * 1000:.1f} μm",
        f"板中心均值 (世界系) : {np.round(s['board_center_mean_world_um'], 2).tolist()} μm",
        f"板中心散布 RMS (世界): {s['board_center_scatter_rms_world_um']:.2f} μm",
        f"平移平台参考点 (mm): 均值 "
        f"{np.round(s['platform_mean_mm'], 3).tolist()}，范围 "
        f"{np.round(s['platform_range_mm'], 3).tolist()}",
        "",
        "解读",
        f"  板中心在相机系里的散布只有 "
        f"{s['board_center_scatter_rms_mm'] * 1000:.1f} μm，说明图像检测和",
        "  平面拟合不是主要误差源；0.110 mm 的枢轴残差主要来自不同俯仰档",
        "  下 X/Y/Z 步数换算的平移补偿不一致。",
        f"  仅 pitch=0 姿态的杆长 {r['yaw_only_rod_length_mm']:.2f} mm 与全局 "
        f"{s['rod_length_mm']:.2f} mm",
        "  相差较大，提示 Z 轴每步位移/轴向（或俯仰档的 Z 补偿）需要重新标定。",
    ]
    return "\n".join(lines)


# ============================================================================
# 3. 等轴测三维图
# ============================================================================

def plot_spatial(records, clouds, centers, summary, out_png: Path):
    yaws = np.array([r["1380_1"] for r in records], dtype=float)
    pitches = np.array([r["1380_2"] for r in records], dtype=float)
    markers = {0: "o", 100: "^", 200: "s"}

    allpts = np.vstack(clouds)
    lo = np.minimum(np.minimum(allpts.min(axis=0), centers.min(axis=0)), 0)
    hi = np.maximum(np.maximum(allpts.max(axis=0), centers.max(axis=0)), 0)
    span = hi - lo
    span[span < 1e-9] = 1.0
    pad = 0.05 * span
    lo, hi = lo - pad, hi + pad
    span = hi - lo

    fig = plt.figure(figsize=(9.2, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(elev=35.264, azim=45)
    norm = Normalize(float(yaws.min()), float(yaws.max()))
    cmap = "viridis"

    # 每个姿态的 7x7 网格连线，便于看清各块标定板的空间朝向
    n = C.BOARD.nx
    for i, P in enumerate(clouds):
        G = P.reshape(n, n, 3)
        col = plt.get_cmap(cmap)(norm(yaws[i]))
        for r in range(n):
            ax.plot(G[r, :, 0], G[r, :, 1], G[r, :, 2],
                    color=col, lw=0.6, alpha=0.55)
        for c in range(n):
            ax.plot(G[:, c, 0], G[:, c, 1], G[:, c, 2],
                    color=col, lw=0.6, alpha=0.55)

    for p in sorted(set(pitches.tolist())):
        idx = np.where(pitches == p)[0]
        pts = np.vstack([clouds[i] for i in idx])
        cs = np.repeat(yaws[idx], [len(clouds[i]) for i in idx])
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cs, cmap=cmap,
                   norm=norm, marker=markers.get(int(p), "o"), s=8,
                   alpha=0.75, depthshade=False,
                   label=f"pitch = {int(p)} 步")

    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c=yaws,
               cmap=cmap, norm=norm, marker="o", s=80,
               edgecolors="k", linewidths=0.6, depthshade=False,
               label="板中心")
    mean_center = np.array(summary["board_center_mean_camera2_mm"])
    ax.scatter(*mean_center, marker="*", s=280, c="red",
               edgecolors="k", linewidths=0.5, depthshade=False,
               label="板中心均值（枢轴）")

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(float(s) for s in span), zoom=1.0)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)", labelpad=8)

    m = ScalarMappable(norm=norm, cmap=cmap)
    m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.6, pad=0.10)
    cb.set_label("偏航步数 (1380_1)")

    r = summary["rms"]
    ax.set_title(
        "枢轴标定：原图反算空间点（等轴测投影）\n"
        f"杆长 {summary['rod_length_mm']:.2f} mm，"
        f"枢轴残差 {r['pivot_mm']:.3f} mm，"
        f"两轴夹角 {summary['yaw_pitch_axis_angle_deg']:.2f}°")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_board_centers_world(records, centers, summary, out_png: Path):
    """仅画 21 个板中心，基于世界坐标系，等轴测投影，单位 μm。"""
    frame = json.loads(
        (ROOT / "world_calibration_result.json")
        .read_text(encoding="utf-8"))["frame"]
    W = np.array(frame["world_from_camera_raw"], dtype=float)
    origin = np.array(frame["origin_camera_mm"], dtype=float)
    Pw = (W @ (centers - origin).T).T * 1000.0

    yaws = np.array([r["1380_1"] for r in records], dtype=float)
    pitches = np.array([r["1380_2"] for r in records], dtype=float)
    markers = {0: "o", 100: "^", 200: "s"}
    norm = Normalize(float(yaws.min()), float(yaws.max()))
    cmap = "viridis"

    mean = Pw.mean(axis=0)
    R = float(np.max(np.ptp(Pw, axis=0))) / 2 * 1.45

    fig = plt.figure(figsize=(8.6, 7.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(elev=35.264, azim=45)
    ax.set_box_aspect((1, 1, 1))

    for p in sorted(set(pitches.tolist())):
        idx = np.where(pitches == p)[0]
        ax.scatter(Pw[idx, 0], Pw[idx, 1], Pw[idx, 2], c=yaws[idx],
                   cmap=cmap, norm=norm, marker=markers.get(int(p), "o"),
                   s=130, edgecolors="k", linewidths=0.7,
                   depthshade=False, label=f"pitch = {int(p)} 步")
    ax.scatter(0, 0, 0, marker="x", s=90, c="black", linewidths=1.6,
               depthshade=False, label="世界原点")

    # 标出偏离较大的姿态，便于回溯
    rms = summary["board_center_scatter_rms_world_um"]
    dist = np.linalg.norm(Pw - mean, axis=1)
    for i in np.where(dist > 2.5 * rms)[0]:
        r = records[i]
        ax.text(Pw[i, 0], Pw[i, 1], Pw[i, 2],
                f" {r['folder']}: yaw={r['1380_1']}, "
                f"pitch={r['1380_2']}",
                fontsize=7, color="0.2",
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec="none", alpha=0.8))

    ax.set_xlim(mean[0] - R, mean[0] + R)
    ax.set_ylim(mean[1] - R, mean[1] + R)
    ax.set_zlim(mean[2] - R, mean[2] + R)
    ax.set_xlabel("世界 X (μm)")
    ax.set_ylabel("世界 Y (μm)")
    ax.set_zlabel("世界 Z (μm)", labelpad=8)

    m = ScalarMappable(norm=norm, cmap=cmap)
    m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.62, pad=0.10)
    cb.set_label("偏航步数 (1380_1)")

    ax.set_title(
        "板中心空间位置（世界坐标系，等轴测投影）\n"
        f"21 个姿态，散布 RMS {summary['board_center_scatter_rms_world_um']:.2f} μm")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def platform_points_world(records):
    """按 X/Y/Z 步数和 world_calibration 的每步位移，反算平移平台参考点（mm）。"""
    wj = json.loads((ROOT / "world_calibration_result.json")
                    .read_text(encoding="utf-8"))
    axes = wj["axes"]
    signs = wj["config"]["axis_signs"]
    step_mm = np.array([axes[a]["step_mm_per_step"] for a in "xyz"],
                       dtype=float)
    sign = np.array([signs[a] for a in "xyz"], dtype=float)
    steps = np.array([[r["X"], r["Y"], r["Z"]] for r in records],
                     dtype=float)
    return steps * step_mm * sign


def plot_platform_points_world(records, P, out_png: Path):
    """仅画 21 个平移平台参考点，世界坐标系，等轴测投影，单位 mm。"""
    yaws = np.array([r["1380_1"] for r in records], dtype=float)
    pitches = np.array([r["1380_2"] for r in records], dtype=float)
    markers = {0: "o", 100: "^", 200: "s"}
    norm = Normalize(float(yaws.min()), float(yaws.max()))
    cmap = "viridis"

    mean = P.mean(axis=0)
    R = float(np.max(np.ptp(P, axis=0))) / 2 * 1.35

    fig = plt.figure(figsize=(8.6, 7.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(elev=35.264, azim=45)
    ax.set_box_aspect((1, 1, 1))

    for p in sorted(set(pitches.tolist())):
        idx = np.where(pitches == p)[0]
        ax.scatter(P[idx, 0], P[idx, 1], P[idx, 2], c=yaws[idx],
                   cmap=cmap, norm=norm, marker=markers.get(int(p), "o"),
                   s=120, edgecolors="k", linewidths=0.7,
                   depthshade=False, label=f"pitch = {int(p)} 步")
    ax.scatter(0, 0, 0, marker="x", s=90, c="black", linewidths=1.6,
               depthshade=False, label="世界原点（步数 0）")

    ax.set_xlim(mean[0] - R, mean[0] + R)
    ax.set_ylim(mean[1] - R, mean[1] + R)
    ax.set_zlim(mean[2] - R, mean[2] + R)
    ax.set_xlabel("世界 X (mm)")
    ax.set_ylabel("世界 Y (mm)")
    ax.set_zlabel("世界 Z (mm)", labelpad=8)

    m = ScalarMappable(norm=norm, cmap=cmap)
    m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.62, pad=0.10)
    cb.set_label("偏航步数 (1380_1)")

    ax.set_title(
        "平移平台参考点空间位置（步数反算，世界坐标系，等轴测投影）\n"
        f"21 个姿态，X/Y/Z 范围 "
        f"{np.ptp(P[:, 0]):.2f} × {np.ptp(P[:, 1]):.2f} × "
        f"{np.ptp(P[:, 2]):.2f} mm")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# 4. 主流程
# ============================================================================

def main() -> int:
    if not REPORT.is_file():
        print(f"找不到标定结果: {REPORT}")
        return 2

    records, clouds, centers, plane_rms, _first, stereo, ref = \
        reconstruct()
    print(f"参考姿态: {records[ref]['folder']}，"
          f"双目标签对应重投影残差 {stereo * 1000:.1f} μm")

    # 空间点 CSV
    with open(HERE / "spatial_points.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["folder", "yaw_steps", "pitch_steps", "dot_index",
                    "x_mm", "y_mm", "z_mm"])
        for i, rec in enumerate(records):
            for j, p in enumerate(clouds[i]):
                w.writerow([rec["folder"], rec["1380_1"], rec["1380_2"],
                            j, f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])

    summary, _rep = build_summary(records, centers, plane_rms,
                                  stereo * 1000, ref)

    P_platform = platform_points_world(records)
    summary["platform_points_mm"] = P_platform.tolist()
    summary["platform_mean_mm"] = P_platform.mean(axis=0).tolist()
    summary["platform_range_mm"] = np.ptp(P_platform, axis=0).tolist()

    with open(HERE / "platform_points.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["folder", "yaw_steps", "pitch_steps",
                    "X_steps", "Y_steps", "Z_steps",
                    "x_mm", "y_mm", "z_mm"])
        for r, p in zip(records, P_platform):
            w.writerow([r["folder"], r["1380_1"], r["1380_2"],
                        r["X"], r["Y"], r["Z"],
                        f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])

    with open(HERE / "board_centers.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["folder", "yaw_steps", "pitch_steps",
                    "x_mm", "y_mm", "z_mm",
                    "plane_rms_mm", "pivot_residual_mm"])
        for rec in summary["per_capture"]:
            w.writerow([rec["folder"], rec["yaw_steps"], rec["pitch_steps"],
                        *[f"{v:.6f}" for v in
                          rec["board_center_camera2_mm"]],
                        f"{rec['plane_rms_mm']:.7f}",
                        f"{rec['pivot_residual_mm']:.7f}"])

    (HERE / "calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    text = summary_text(summary)
    (HERE / "calibration_summary.txt").write_text(text + "\n",
                                                  encoding="utf-8")

    plot_spatial(records, clouds, centers, summary,
                 HERE / "spatial_points_3d_all.png")
    plot_board_centers_world(records, centers, summary,
                             HERE / "spatial_points_3d.png")
    plot_platform_points_world(records, P_platform,
                               HERE / "platform_points_3d.png")

    print()
    print(text)
    print()
    print(f"空间点 CSV : {HERE / 'spatial_points.csv'}")
    print(f"板中心 CSV : {HERE / 'board_centers.csv'}")
    print(f"摘要 JSON  : {HERE / 'calibration_summary.json'}")
    print(f"板中心三维图: {HERE / 'spatial_points_3d.png'}")
    print(f"全部空间点图: {HERE / 'spatial_points_3d_all.png'}")
    print(f"平台参考点图: {HERE / 'platform_points_3d.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
