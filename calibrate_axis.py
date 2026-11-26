# -*- coding: utf-8 -*-
"""
五自由度平台枢轴（RCM）标定：杆长 + 俯仰/偏航步数与角度关系
===============================================================================

数据：captures_axis/<编号>/{LL.png, LR.png, data.json}
      data.json 记录五个轴的位置（电机步）：X/Y/Z + 1380_1（偏航）+ 1380_2（俯仰）

标定板通过长杆伸进视野，板中心始终位于枢轴点（先前标定的世界原点）。

方法
----
1. 识别两台相机中的 49 个圆点（光照归一化后 Otsu，解决背景明暗不均），
   用参考照片（偏航=0、俯仰=0）的网格单应给圆点编号；其余照片按最近邻
   继承编号；两台相机之间的编号对应关系由双目重投影残差最小的
   8 种网格对称变换确定。
2. 每对照片根据先前的双目标定参数（R32、t32）反解 49 个圆点在 LL 相机
   坐标系中的三维坐标；用最小二乘平面基底（SVD）求标定板位姿 (R_i, O_i)。
3. 枢轴标定：板中心 = 平台平移 t_i + R_i·v，其中 t_i 由 X/Y/Z 步数按
   先前标定的每步位移（step_mm_per_step × 轴向）换算。对 21 个姿态联立
   线性方程组，用 SVD 最小二乘解出 v 与枢轴位置；|v| 即杆的有效长度
   （平台旋转中心到板中心的距离）。
4. 步数-角度：把每张照片相对参考姿态的旋转矩阵转成旋转向量 ω_i，
   用精确两轴模型 R_i = R_a(α·yaw_i)·R_b(β·pitch_i) 做最小二乘，
   得到偏航/俯仰轴的每步角度和轴向；另给线性回归结果作对照。

结果写入 captures_axis/axis_calibration.json。

用法：python calibrate_axis.py
"""

from __future__ import annotations

import json
import sys
import itertools
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

import solve_steps as S

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "captures_axis"
REPORT_PATH = CAPTURE_DIR / "axis_calibration.json"

CALIB = S.CALIBRATION
BOARD = S.BoardSpec(CALIB.board_nx, CALIB.board_ny, CALIB.pitch_mm)
OPTS = S.DetectOptions(dot_min_axis_ratio=0.35)

# 先前标定结果里的坐标系信息（正交化版本用于物理几何）
_WORLD_JSON = json.loads(
    (ROOT / "world_calibration_result.json").read_text(encoding="utf-8"))
FRAME = _WORLD_JSON["frame"]
W_RAW = np.array(FRAME["world_from_camera_raw"], dtype=float)
W_ORTH = np.array(FRAME["world_from_camera_orthonormal"], dtype=float)
AXES_CAM = np.array([FRAME["raw_axes_camera"][a] for a in "xyz"], dtype=float)
STEP_MM = np.array([CALIB.step_mm_per_step[a] for a in "xyz"], dtype=float)


# ============================================================================
# 1. 读图与圆点检测
# ============================================================================

def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return gray


def normalize_gray(gray: np.ndarray) -> np.ndarray:
    """大尺度高斯背景归一化：背景明暗不均时 Otsu 会把整片背景当目标。"""
    f = gray.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), 25)
    return np.clip(f / bg * 255.0, 0, 255).astype(np.uint8)


def detect_points(path: Path) -> np.ndarray:
    pts, _, _, _ = S.detect_dots(normalize_gray(read_image(path)), BOARD, OPTS)
    return np.asarray(pts, dtype=np.float64)


def order_grid(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """把 49 个无序点按 7x7 网格编号（四角单应 + SVD 匹配）。"""
    ideal = BOARD.object_points()
    xmax = (BOARD.nx - 1) * BOARD.pitch_mm
    ymax = (BOARD.ny - 1) * BOARD.pitch_mm
    quad0 = np.float32([[0, 0], [xmax, 0], [xmax, ymax], [0, ymax]])
    best = (np.inf, pts)
    for corners in S._corner_candidates(pts):
        cw = S._order_cw(corners)
        for shift in range(4):
            base = np.roll(cw, shift, axis=0)
            for dst in (base, base[::-1]):
                H = cv2.getPerspectiveTransform(quad0,
                                                np.asarray(dst, np.float32))
                pred = cv2.perspectiveTransform(
                    ideal.reshape(-1, 1, 2).astype(np.float32),
                    H).reshape(-1, 2)
                _, cidx = linear_sum_assignment(
                    np.linalg.norm(pred[:, None] - pts[None], axis=2))
                rms = float(np.sqrt(np.mean(
                    np.sum((pred - pts[cidx]) ** 2, axis=1))))
                if rms < best[0]:
                    best = (rms, pts[cidx])
    return best[1], best[0]


def match_to_reference(pts: np.ndarray, ref_pts: np.ndarray) -> np.ndarray:
    """按几何最近（匈牙利算法）把当前点继承参考照片的编号。"""
    _, cidx = linear_sum_assignment(
        np.linalg.norm(pts[:, None] - ref_pts[None], axis=2))
    return pts[cidx]


def to_camera_mm(pts_px: np.ndarray, cam) -> np.ndarray:
    out = np.empty_like(pts_px)
    for i, (u, v) in enumerate(pts_px):
        out[i, 0], out[i, 1] = cam.pixel_to_cam_xy(float(u), float(v))
    return out


# ============================================================================
# 2. 双目标定板位姿
# ============================================================================

A_STEREO = np.vstack([np.eye(3)[:2], CALIB.R32[:2, :]])
OBJ = BOARD.object_points()


def stereo_camera2(c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
    """(Xc2,Yc2) 和 (Xc3,Yc3) -> LL 相机坐标系三维点。"""
    b = np.array([c2[0], c2[1],
                  c3[0] - CALIB.t32_mm[0],
                  c3[1] - CALIB.t32_mm[1]], dtype=float)
    x, *_ = np.linalg.lstsq(A_STEREO, b, rcond=None)
    return x


def stereo_residual(c2: np.ndarray, c3: np.ndarray) -> float:
    b = np.array([c2[0], c2[1], c3[0] - CALIB.t32_mm[0],
                  c3[1] - CALIB.t32_mm[1]], dtype=float)
    x, *_ = np.linalg.lstsq(A_STEREO, b, rcond=None)
    return float(np.linalg.norm(A_STEREO @ x - b))


def d4_permutations(n: int) -> list[np.ndarray]:
    idx = np.arange(n * n).reshape(n, n)
    fns = (lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2),
           lambda a: np.rot90(a, 3), lambda a: a.T, lambda a: np.fliplr(a),
           lambda a: np.flipud(a), lambda a: np.rot90(np.fliplr(a), 1))
    return [f(idx).reshape(-1) for f in fns]


def fit_board_pose(P3: np.ndarray):
    """三维点云 + 已知板坐标 -> (O, B, 平面残差)，B=[u,v,n] 正交。"""
    D = np.column_stack([np.ones(len(OBJ)), OBJ])
    Cf, *_ = np.linalg.lstsq(D, P3, rcond=None)
    res = P3 - D @ Cf
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    O, u, v = Cf[0], Cf[1], Cf[2]
    u = u / np.linalg.norm(u)
    v = v - (u @ v) * u
    v = v / np.linalg.norm(v)
    return O, np.column_stack([u, v, np.cross(u, v)]), rms


def rotation_vector(R: np.ndarray) -> np.ndarray:
    ang = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-14:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) * ang / (2 * np.sin(ang))


# ============================================================================
# 3. 步数 -> 角度
# ============================================================================

def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _expm(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    K = _skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _unit(p: np.ndarray) -> np.ndarray:
    return p / np.linalg.norm(p)


def fit_two_axis_rotation(R: np.ndarray, yaw: np.ndarray, pitch: np.ndarray):
    """
    拟合 R_i = R_a(alpha*yaw_i) · R_b(beta*pitch_i)。

    返回 dict：两轴方向（相机系）、每步角度、残差。
    """
    # 线性初值：ω_i ≈ yaw_i*u + pitch_i*w
    omega = np.array([rotation_vector(Ri) for Ri in R])
    coef, *_ = np.linalg.lstsq(
        np.column_stack([yaw, pitch]), omega, rcond=None)
    u, w = coef[0], coef[1]
    p0 = np.concatenate([_unit(u), _unit(w),
                         [np.linalg.norm(u), np.linalg.norm(w)]])

    def residuals(p):
        a, b = _unit(p[:3]), _unit(p[3:6])
        alpha, beta = p[6], p[7]
        out = []
        for i in range(len(yaw)):
            Rm = _expm(alpha * yaw[i] * a) @ _expm(beta * pitch[i] * b)
            out.extend(rotation_vector(Rm.T @ R[i]))
        return np.asarray(out)

    sol = least_squares(residuals, p0, method="lm", max_nfev=20000)
    a, b = _unit(sol.x[:3]), _unit(sol.x[3:6])
    alpha, beta = float(sol.x[6]), float(sol.x[7])
    rms = float(np.degrees(np.sqrt(np.mean(sol.fun ** 2))))
    return {
        "yaw_axis_camera": a,
        "pitch_axis_camera": b,
        "yaw_rad_per_step": alpha,
        "pitch_rad_per_step": beta,
        "rms_deg": rms,
        "axis_angle_deg": float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))),
    }


# ============================================================================
# 4. 枢轴标定
# ============================================================================

def pivot_fit(R: np.ndarray, t: np.ndarray):
    """P = t_i + R_i·v，SVD 最小二乘求 v、P 及残差/协方差。"""
    n = len(R)
    A = np.zeros((3 * n, 6))
    b = np.zeros(3 * n)
    for i in range(n):
        A[3 * i:3 * i + 3, :3] = R[i]
        A[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -t[i]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = (A @ x - b).reshape(-1, 3)
    sigma2 = float(np.sum(res ** 2)) / max(1, 3 * n - 6)
    cov = sigma2 * np.linalg.inv(A.T @ A)
    v, pivot = x[:3], x[3:]
    L = float(np.linalg.norm(v))
    sigma_L = float(np.sqrt(max(v @ cov[:3, :3] @ v, 0.0)) / L)
    return {
        "v": v,
        "pivot": pivot,
        "length": L,
        "sigma_L": sigma_L,
        "residual": res,
        "rms": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))),
        "max": float(np.max(np.linalg.norm(res, axis=1))),
    }


# ============================================================================
# 5. 主流程
# ============================================================================

def main() -> int:
    folders = sorted((p for p in CAPTURE_DIR.iterdir() if p.is_dir()),
                     key=lambda p: int(p.name))
    if len(folders) < 6:
        print(f"{CAPTURE_DIR} 里的照片组太少: {len(folders)}")
        return 1

    records, px = [], {"LL": [], "LR": []}
    for folder in folders:
        rec = json.loads((folder / "data.json").read_text(encoding="utf-8"))
        records.append({"folder": folder.name, "steps": rec})
        px["LL"].append(detect_points(folder / "LL.png"))
        px["LR"].append(detect_points(folder / "LR.png"))
    print(f"检测完成: {len(folders)} 组 x 2 相机")

    # 参考照片：偏航=0 且俯仰=0
    ref = next(i for i, r in enumerate(records)
               if r["steps"]["1380_1"] == 0 and r["steps"]["1380_2"] == 0)
    print(f"参考姿态: {records[ref]['folder']} (yaw=0, pitch=0)")

    ref_px = {c: order_grid(px[c][ref])[0] for c in ("LL", "LR")}
    mm = {"LL": [], "LR": []}
    for i in range(len(records)):
        mm["LL"].append(to_camera_mm(
            match_to_reference(px["LL"][i], ref_px["LL"]), CALIB.ll_camera))
        mm["LR"].append(to_camera_mm(
            match_to_reference(px["LR"][i], ref_px["LR"]), CALIB.lr_camera))

    # 两台相机圆点编号的对称对应关系：双目重投影残差最小
    best_perm, best_rms = None, np.inf
    for perm in d4_permutations(BOARD.nx):
        rs = [stereo_residual(mm["LL"][ref][j], mm["LR"][ref][perm[j]])
              for j in range(BOARD.n_points)]
        rms = float(np.sqrt(np.mean(np.square(rs))))
        if rms < best_rms:
            best_perm, best_rms = perm, rms
    print(f"双目标签对应: perm={best_perm.tolist()}, "
          f"重投影残差 {best_rms * 1000:.1f} um")

    # 每张照片的板位姿（LL 相机坐标系）
    poses = []
    for i in range(len(records)):
        P3 = np.array([stereo_camera2(mm["LL"][i][j],
                                      mm["LR"][i][best_perm[j]])
                       for j in range(BOARD.n_points)])
        O, B, rms = fit_board_pose(P3)
        poses.append((O, B, rms))

    B_ref = poses[ref][1]
    R = np.array([B @ B_ref.T for _, B, _ in poses])

    # 步数 -> 相机系平移（沿用先前标定的每步位移和轴向）
    steps = np.array([[r["steps"]["X"], r["steps"]["Y"], r["steps"]["Z"]]
                      for r in records], dtype=float)
    t = (steps * STEP_MM) @ AXES_CAM

    pivot = pivot_fit(R, t)

    yaw = np.array([r["steps"]["1380_1"] for r in records], dtype=float)
    pitch = np.array([r["steps"]["1380_2"] for r in records], dtype=float)

    # 稳健性对照：只用 pitch=0 的 7 个姿态（俯仰补偿不参与）
    idx0 = np.where(pitch == 0)[0]
    pivot0 = pivot_fit(R[idx0], t[idx0]) if len(idx0) >= 4 else None
    rot = fit_two_axis_rotation(R, yaw, pitch)

    # 线性回归（对照，angle = slope * step）
    omega = np.array([rotation_vector(Ri) for Ri in R])
    lin, *_ = np.linalg.lstsq(np.column_stack([yaw, pitch]), omega, rcond=None)

    def axis_info(axis_cam, rad_per_step):
        axis_world_orth = W_ORTH @ axis_cam
        axis_world_raw = _unit(W_RAW @ axis_cam)
        deg = float(np.degrees(rad_per_step))
        return {
            "deg_per_step": deg,
            "rad_per_step": float(rad_per_step),
            "steps_per_deg": float(1.0 / deg),
            "steps_per_rev": float(360.0 / deg),
            "axis_camera2": axis_cam.tolist(),
            "axis_world_orthonormal": _unit(axis_world_orth).tolist(),
            "axis_world_raw": axis_world_raw.tolist(),
        }

    v, L = pivot["v"], pivot["length"]
    report = {
        "format_version": 1,
        "description": "五自由度平台枢轴(RCM)标定：杆长与偏航/俯仰步数-角度关系",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(CAPTURE_DIR.name),
        "generated_by": "calibrate_axis.py",
        "reference_capture": records[ref]["folder"],
        "reference_note": "参考照片的 1380_1=0、1380_2=0，其姿态定义为零位",
        "method": {
            "pose": "双目重建 49 圆点 -> 最小二乘平面基底（SVD）",
            "pivot": "板中心 P = t_i + R_i·v，21 个姿态联立，SVD 最小二乘求 v",
            "angle": "R_i = R_a(α·yaw_i)·R_b(β·pitch_i) 非线性最小二乘，"
                     "初值来自旋转向量线性回归",
            "frames": "几何量在 LL 相机坐标系（正交、物理 mm）中计算；"
                      "t_i 用先前标定的 step_mm_per_step 与 raw_axes_camera 换算",
        },
        "translation_mapping": {
            "note": "平台平移（LL 相机系 mm）= 步数 · matrix_camera2_per_step；"
                    "第 k 行 = 第 k 轴每步位移 × 该轴相机系方向",
            "step_mm_per_step": {a: float(CALIB.step_mm_per_step[a])
                                 for a in "xyz"},
            "axes_camera2": {a: AXES_CAM[i].tolist() for i, a in enumerate("xyz")},
            "matrix_camera2_per_step": (STEP_MM[:, None] * AXES_CAM).tolist(),
        },
        "pivot": {
            "rod_length_mm": L,
            "rod_length_sigma_mm": pivot["sigma_L"],
            "rod_vector_camera2_mm": v.tolist(),
            "rod_vector_world_orthonormal_mm": (W_ORTH @ v).tolist(),
            "rod_vector_world_raw_mm": (W_RAW @ v).tolist(),
            "pivot_point_camera2_mm": pivot["pivot"].tolist(),
            "residual_rms_mm": pivot["rms"],
            "residual_max_mm": pivot["max"],
            "n_poses": len(records),
            "yaw_only_rod_length_mm": (
                None if pivot0 is None else pivot0["length"]),
            "yaw_only_rod_length_sigma_mm": (
                None if pivot0 is None else pivot0["sigma_L"]),
        },
        "yaw": dict(id="1380_1", **axis_info(rot["yaw_axis_camera"],
                                             rot["yaw_rad_per_step"])),
        "pitch": dict(id="1380_2", **axis_info(rot["pitch_axis_camera"],
                                               rot["pitch_rad_per_step"])),
        "angle_fit": {
            "rms_deg": rot["rms_deg"],
            "yaw_pitch_axis_angle_deg": rot["axis_angle_deg"],
            "linear_check_yaw_rad_per_step":
                float(np.linalg.norm(lin[0])),
            "linear_check_pitch_rad_per_step":
                float(np.linalg.norm(lin[1])),
            "sign_note": "正向步数使标定板绕对应轴向按右手定则旋转 "
                         "deg_per_step 度；若实际方向相反，把轴向和角度同时取反即可",
        },
        "quality": {
            "detection": "光照归一化(σ=25) + 原检测流程；49 点网格 RMS 见每张照片",
            "pivot_rms_mm": pivot["rms"],
            "yaw_only_rms_mm": None if pivot0 is None else pivot0["rms"],
            "note": "同一俯仰档内（只变偏航）枢轴残差约 0.011 mm；全局残差"
                    "主要来自不同俯仰档之间 X/Y/Z 补偿量的不一致。杆长与 Z 轴"
                    "每步位移标定相关：若平台 Z 轴实际步长与先前标定的 "
                    "8.756e-5 mm/步不同，杆长会按同一比例变化。",
        },
        "per_capture": [],
    }

    for i, (rec, (O, B, prms)) in enumerate(zip(records, poses)):
        report["per_capture"].append({
            "folder": rec["folder"],
            "steps": rec["steps"],
            "board_center_camera2_mm": (
                O + (BOARD.nx - 1) * BOARD.pitch_mm / 2 * (B[:, 0] + B[:, 1])
            ).tolist(),
            "board_rotation_vector_deg": np.degrees(
                rotation_vector(R[i])).tolist(),
            "plane_rms_mm": prms,
            "pivot_residual_mm": float(
                np.linalg.norm(pivot["residual"][i])),
        })

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 终端摘要 ----
    print("\n" + "=" * 72)
    print("枢轴标定结果（LL 相机坐标系，物理 mm）")
    print("-" * 72)
    print(f"  杆长 |v|          : {L:.2f} ± {pivot['sigma_L']:.2f} mm")
    print(f"  杆向量 v          : {np.round(v, 3).tolist()}")
    print(f"  枢轴残差          : {pivot['rms']:.4f} mm "
          f"(max {pivot['max']:.4f})")
    if pivot0 is not None:
        print(f"  仅用 pitch=0 姿态 : {pivot0['length']:.2f} ± "
              f"{pivot0['sigma_L']:.2f} mm "
              f"(残差 {pivot0['rms']:.4f} mm)")
    print("\n步数-角度")
    print("-" * 72)
    for name, info in (("偏航 1380_1", report["yaw"]),
                       ("俯仰 1380_2", report["pitch"])):
        print(f"  {name}: {info['deg_per_step']:.7f} °/步  "
              f"({info['steps_per_deg']:.1f} 步/°  "
              f"{info['steps_per_rev']:.0f} 步/圈)")
    print(f"  旋转拟合残差      : {rot['rms_deg']:.4f} °")
    print(f"  两轴夹角          : {rot['axis_angle_deg']:.2f} °")
    print(f"\n结果已写入: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
