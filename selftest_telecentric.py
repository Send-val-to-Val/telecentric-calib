# -*- coding: utf-8 -*-
"""
远心相机标定自检程序（与真实标定使用同一套算法）
===============================================================================

为什么要有这个程序
------------------
真实标定数据的"真值"只能来自论文/位移台，无法逐项验证。这里用已知参数的
合成数据走一遍**完全相同的求解链**（core.solve_calibration），从而回答：

    "如果内参、畸变、旋转真值是这些数，程序能不能把它们找回来？"

自检分三部分
------------
  A. 数值链自检
     直接构造 8 个位姿下的 49 点对应（含 s1/s2 的 Z 向平移），
     加 0.02 px 高斯噪声，调用 core.solve_calibration，
     比较 alpha/beta/gamma/k1/k2/R/t 与真值。

  B. 识别与排序自检
     用 OpenCV 画一张带三角形标记的 7x7 圆点标定板图像，
     调用 core.detect_dots / find_triangle / order_board_points，
     检查 49 个点的排序是否与渲染时的理想顺序一致。

  C. 端到端自检
     渲染 8 张标定图写成临时文件，调用 core.calibrate_camera
     （与真实程序完全相同的入口），检查能否从图像恢复真值。

运行
----
    cd C:\\Users\\jack2\\Desktop\\微视觉\\telecentric_calib
    python selftest_telecentric.py

可选参数：
    --seed 123             随机种子
    --keep-rendered DIR    保留 C 部分渲染的图，便于人工查看
    --no-image-test        跳过 B、C，只跑数值链
    --no-e2e               跳过 C，只跑 A、B
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Windows 下通过管道重定向输出时，默认编码可能是 GBK；统一成 UTF-8，避免中文乱码。
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from core import (BoardSpec, CalibOptions, ViewRecord, calibrate_camera,
                  detect_dots, find_triangle, imwrite_unicode,
                  order_board_points, rodrigues, rotation_angle_deg,
                  solve_calibration, _estimate_pitch_px, _find_grid_corners)


# ============================================================================
# 1. 真值（取硕士论文表 5-3 中 c2 的量级）
# ============================================================================

W_IMG, H_IMG = 1024, 768

TRUE_ALPHA = 525.61          # px/mm
TRUE_BETA = 525.92           # px/mm
TRUE_GAMMA = 0.29            # px/mm
TRUE_K1 = -1.5e-7            # 像素制径向畸变
TRUE_K2 = 1.0e-13            # 像素制径向畸变
TRUE_U0 = W_IMG / 2.0        # 512
TRUE_V0 = H_IMG / 2.0        # 384

PITCH_MM = 0.125
ZD_MM = 0.125                # s1 -> s2 沿板 Z 的位移
PIXEL_SIZE_MM = 0.00375
NOISE_PX = 0.02              # 亚像素圆点中心噪声

# 参考位姿的"标称"三轴方向。
# 本程序约定的板坐标系（见 core.order_board_points）：
#   +X 指向图像中顺时针序列的前一个角点（标准视角下 = 图像向下）
#   +Y 指向顺时针序列的后一个角点（标准视角下 = 图像向右）
# 因此取 R0 使 X->相机 y，Y->相机 x，Z->-相机 z（板法向朝相机）。
# 这样 r33<0，和论文"板坐标 Z 指向观察者"的约定一致。
R0 = np.array([[0.0, 1.0, 0.0],
               [1.0, 0.0, 0.0],
               [0.0, 0.0, -1.0]], dtype=np.float64)

# 在标称姿态上加一点倾斜，让 r13/r23 不为 0，s1/s2 的 Z 位移才在图像上可见
DELTA_REF_DEG = np.array([8.0, -6.0, 12.0])
R_REF = rodrigues(np.deg2rad(DELTA_REF_DEG)) @ R0

# 让板中心大致落在图像中心：目标板中心相机坐标 (mm)
T_TARGET = np.array([0.05, 0.02], dtype=np.float64)

# 8 个位姿：第 0 个是 s1，第 1 个是 s2（同姿态、沿板 Z 平移 ZD_MM），
# 其余 6 个绕相机三轴旋转 ±15° 左右，保证内参可辨识。
DELTAS_DEG = [
    (0.0, 0.0, 0.0),        # s1
    (0.0, 0.0, 0.0),        # s2（R 与 s1 相同，只是 t 沿板 Z 平移）
    (12.0, -8.0, 5.0),
    (-10.0, 14.0, -7.0),
    (18.0, 5.0, 12.0),
    (-15.0, -12.0, 4.0),
    (7.0, 18.0, -10.0),
    (-6.0, -9.0, 15.0),
]


# ============================================================================
# 2. 投影模型（与 core 中的模型公式完全一致）
# ============================================================================

def project_points(obj_xy: np.ndarray, R: np.ndarray, t: np.ndarray,
                   alpha=TRUE_ALPHA, beta=TRUE_BETA, gamma=TRUE_GAMMA,
                   k1=TRUE_K1, k2=TRUE_K2,
                   u0=TRUE_U0, v0=TRUE_V0) -> np.ndarray:
    """
    远心相机投影（物点在板平面 Z=0 上）。

        Xc = r11*X + r12*Y + tx
        Yc = r21*X + r22*Y + ty
        x  = alpha*Xc + gamma*Yc
        y  = beta*Yc
        u  = u0 + x*(1 + k1*r^2 + k2*r^4)
        v  = v0 + y*(1 + k1*r^2 + k2*r^4)

    注意：Z=0 时 r13/r23 不出现在 Xc/Yc 里，它们只通过 s1/s2 的平移
    t2 = t1 + R[:,2]*zd 影响图像——这正是论文用 125 µm 位移消歧的原理。
    """
    X = obj_xy[:, 0]
    Y = obj_xy[:, 1]
    Xc = R[0, 0] * X + R[0, 1] * Y + t[0]
    Yc = R[1, 0] * X + R[1, 1] * Y + t[1]

    x = alpha * Xc + gamma * Yc
    y = beta * Yc
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * r2 * r2

    return np.column_stack([u0 + x * rad, v0 + y * rad])


def make_views(board: BoardSpec, zd: float):
    """
    生成 8 个位姿的 (name, R, t, obj_xy)。
    t 的选取：把板中心 (0.375,0.375,0) 放到 T_TARGET，保证板始终在视场内。
    s2 的 t 按 t1 + R[:,2]*zd 生成——严格对应"同姿态、沿板法向平移 zd"。
    """
    center3 = np.array([(board.nx - 1) * board.pitch_mm / 2.0,
                        (board.ny - 1) * board.pitch_mm / 2.0,
                        0.0])
    obj = board.object_points()

    names, Rs, ts, objs = [], [], [], []
    t_s1 = None
    R_s1 = None

    for i, d in enumerate(DELTAS_DEG):
        R = rodrigues(np.deg2rad(np.asarray(d, dtype=np.float64))) @ R_REF

        if i == 0:
            t = T_TARGET - (R @ center3)[:2]
            t_s1, R_s1 = t.copy(), R.copy()
        elif i == 1:
            # s2：与 s1 完全相同的 R；沿板 Z 轴（R 的第三列）平移 zd
            R = R_s1.copy()
            t = t_s1 + R_s1[:2, 2] * zd
        else:
            t = T_TARGET - (R @ center3)[:2]

        names.append("s1" if i == 0 else ("s2" if i == 1 else f"v{i + 1}"))
        Rs.append(R)
        ts.append(np.asarray(t, dtype=np.float64))
        objs.append(obj)

    return names, Rs, ts, objs


def make_records(board: BoardSpec, zd: float, seed: int, noise: float):
    """把 8 个位姿投影成像素点，加噪声，包装成 core.ViewRecord。"""
    rng = np.random.default_rng(seed)
    names, Rs, ts, objs = make_views(board, zd)
    records = []
    for name, R, t, obj in zip(names, Rs, ts, objs):
        uv = project_points(obj, R, t)
        if noise > 0:
            uv = uv + rng.normal(0.0, noise, size=uv.shape)
        records.append(ViewRecord(
            name=name,
            path=None,
            obj_xy=obj.copy(),
            img_uv=uv,
            image_size=(W_IMG, H_IMG),
        ))
    return records, R_REF


# ============================================================================
# 3. 合成图像渲染
# ============================================================================

def triangle_object_points(pitch_mm: float) -> np.ndarray:
    """
    三角形标记在板坐标系中的 3 个顶点 (mm)。

    放在原点角 (0,0) 的外侧：从原点沿 (-X,-Y) 方向出去 0.9 个点距，
    形状是指向外侧的实心三角形。真实标定板上三角形在哪一侧由实物决定；
    这里与 order_board_points 的"三角形角=原点"约定配合。
    """
    d = np.array([-1.0, -1.0]) / math.sqrt(2.0)   # 由板中心指向原点外侧
    p = np.array([1.0, -1.0]) / math.sqrt(2.0)    # 垂直于 d
    c = 0.90 * pitch_mm * d
    tip = c + 0.35 * pitch_mm * d
    b1 = c - 0.15 * pitch_mm * d + 0.30 * pitch_mm * p
    b2 = c - 0.15 * pitch_mm * d - 0.30 * pitch_mm * p
    return np.array([tip, b1, b2], dtype=np.float64)


def render_board(path: Path, R: np.ndarray, t: np.ndarray,
                 board: BoardSpec, draw_triangle: bool = True):
    """
    渲染一张标定板灰度图（黑点白底），返回 (图像, 49 点理想像素坐标)。

    亚像素绘制：OpenCV 的 shift=4 表示坐标以 1/16 像素为单位，
    这样圆心不会被取整到整数像素，避免人为引入 0.5 px 量化误差。
    """
    img = np.full((H_IMG, W_IMG), 255, dtype=np.uint8)
    obj = board.object_points()
    uv = project_points(obj, R, t)

    pitch_px = TRUE_ALPHA * board.pitch_mm
    radius_px = 0.29 * pitch_px
    SHIFT = 4

    for u, v in uv:
        cv2.circle(
            img,
            (int(round(u * (1 << SHIFT))), int(round(v * (1 << SHIFT)))),
            int(round(radius_px * (1 << SHIFT))),
            0, -1, cv2.LINE_AA, SHIFT)

    if draw_triangle:
        tri_mm = triangle_object_points(board.pitch_mm)
        tri_uv = project_points(tri_mm, R, t)
        tri_pts = np.round(tri_uv * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(img, [tri_pts], 0, cv2.LINE_AA, SHIFT)

    path.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(path, img)
    return img, uv


# ============================================================================
# 4. 比较与打印
# ============================================================================

def check(label: str, est: float, true: float, tol: float,
          rel: bool = False):
    """打印一行比较结果，返回是否通过。"""
    if rel:
        denom = abs(true) if abs(true) > 1e-15 else 1.0
        err = abs(est - true) / denom
        err_s = f"{err * 100.0:8.3f}%"
        tol_s = f"{tol * 100.0:.1f}%"
    else:
        err = abs(est - true)
        err_s = f"{err:12.6e}"
        tol_s = f"{tol:.2e}"
    ok = bool(err <= tol)
    print(f"    {label:<28s} 估计={est: .9e}  真值={true: .9e}  "
          f"误差={err_s}  容差={tol_s}  {'PASS' if ok else 'FAIL'}")
    return ok


def check_rotation(label: str, R_est: np.ndarray, R_true: np.ndarray,
                   tol_deg: float):
    ang = rotation_angle_deg(R_est, R_true)
    ok = ang <= tol_deg
    print(f"    {label:<28s} 夹角={ang:.6f} deg  容差={tol_deg:.3f} deg  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def check_vector(label: str, est: np.ndarray, true: np.ndarray, tol: float):
    d = np.linalg.norm(np.asarray(est) - np.asarray(true))
    ok = d <= tol
    print(f"    {label:<28s} 误差={d:.6e}  容差={tol:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# ============================================================================
# 5. 自检 A：数值求解链
# ============================================================================

def part_a(board: BoardSpec, opts: CalibOptions, seed: int) -> list[bool]:
    print()
    print("=" * 78)
    print("  自检 A：同算法数值链（合成对应点 -> core.solve_calibration）")
    print("=" * 78)
    print(f"  真值 alpha={TRUE_ALPHA}, beta={TRUE_BETA}, gamma={TRUE_GAMMA}")
    print(f"       k1={TRUE_K1:.3e}, k2={TRUE_K2:.3e}, "
          f"(u0,v0)=({TRUE_U0},{TRUE_V0})")
    print(f"       噪声 sigma={NOISE_PX} px, 图像 {W_IMG}x{H_IMG}")

    records, _ = make_records(board, opts.z_shift_mm, seed, NOISE_PX)
    res = solve_calibration(records, (0, 1), opts, camera_name="selftest-A")

    print("\n  真值 vs 估计：")
    checks = [
        check("alpha (px/mm)", res.alpha, TRUE_ALPHA, 0.5),
        check("beta  (px/mm)", res.beta, TRUE_BETA, 0.5),
        check("gamma (px/mm)", res.gamma, TRUE_GAMMA, 0.2),
        check("k1 (pixel)", res.k1, TRUE_K1, 0.25, rel=True),
        check("k2 (pixel)", res.k2, TRUE_K2, 0.90, rel=True),
        check_rotation("R_ref", res.R_ref, R_REF, 0.10),
        check_vector("t_ref (mm)", res.t_ref, _true_t(board, opts), 0.005),
        check("重投影 RMS (px)", res.rms, 0.0, 0.05),
    ]

    # 额外检查：放大倍数（由 alpha 换算）
    m_est = res.alpha * opts.pixel_size_mm
    m_true = TRUE_ALPHA * opts.pixel_size_mm
    check("放大倍数 m", m_est, m_true, 0.002)

    return checks


def _true_t(board: BoardSpec, opts: CalibOptions) -> np.ndarray:
    """从合成位姿里取出 s1 的真实 (tx,ty)（make_views 已经算好）。"""
    _, _, ts, _ = make_views(board, opts.z_shift_mm)
    return ts[0]


# ============================================================================
# 6. 自检 B：圆点识别 + 7x7 排序
# ============================================================================

def part_b(board: BoardSpec, opts: CalibOptions,
           workdir: Path) -> list[bool]:
    print()
    print("=" * 78)
    print("  自检 B：OpenCV 圆点识别 + 三角形定位 + 49 点排序")
    print("=" * 78)

    _, _, ts, _ = make_views(board, opts.z_shift_mm)
    R = R_REF
    t = ts[0]

    img_path = workdir / "detect_test.png"
    img, gt = render_board(img_path, R, t, board, draw_triangle=True)
    print(f"  渲染图像: {img_path}")

    centers, binary, info, det_score = detect_dots(img, board, opts)
    print(f"  圆点检测: {info}; 得到 {len(centers)} 个圆点")

    corners = _find_grid_corners(centers, board)
    if corners is None:
        print("  [FAIL] 无法确定 4 个网格角点")
        return [False]

    pitch_px = _estimate_pitch_px(centers)
    tri, tri_method = find_triangle(binary, corners, pitch_px)
    print(f"  三角形标记: 方法={tri_method}, 质心={None if tri is None else np.round(tri, 2)}")

    ordered, obj, order_rms, k, cw = order_board_points(
        centers, board, tri, None)
    print(f"  排序 RMS = {order_rms:.4f} px; 原点角序号 k={k}")
    print(f"  顺时针四角:\n{np.round(cw, 2)}")

    err = np.linalg.norm(ordered - gt, axis=1)
    max_err = float(err.max())
    print(f"  与渲染理想坐标比较: max={max_err:.4f} px, "
          f"RMS={float(np.sqrt(np.mean(err ** 2))):.4f} px")

    # 注意：order_rms 是"四角单应预测全部 49 点"的残差，它会包含径向畸变
    # 造成的非仿射成分（本自检故意用了较大的 k1）。排序本身是否正确，
    # 看的是与渲染理想坐标的 max_err。所以 order_rms 用程序默认的 2 px 门槛。
    checks = [
        len(centers) == board.n_points,
        order_rms < 2.0,
        max_err < 1.0,
        tri is not None,
    ]
    print(f"  [{'PASS' if all(checks) else 'FAIL'}] "
          f"(49 点 / 排序 RMS<2.0 / 最大点误差<1.0 / 三角形可识别)")
    return checks


# ============================================================================
# 7. 自检 C：端到端（渲染 8 张图 -> calibrate_camera）
# ============================================================================

def part_c(board: BoardSpec, opts: CalibOptions, workdir: Path,
           keep_dir: str | None) -> list[bool]:
    print()
    print("=" * 78)
    print("  自检 C：端到端（8 张渲染图写入文件 -> core.calibrate_camera）")
    print("=" * 78)

    names, Rs, ts, _ = make_views(board, opts.z_shift_mm)
    img_dir = workdir / "e2e"
    img_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for name, R, t in zip(names, Rs, ts):
        p = img_dir / f"{name}.bmp"
        render_board(p, R, t, board, draw_triangle=True)
        paths.append(p)
    print(f"  已渲染 {len(paths)} 张图到 {img_dir}")

    # 用与真实标定完全相同的入口函数
    opts_c = CalibOptions(
        board_nx=opts.board_nx, board_ny=opts.board_ny,
        pitch_mm=opts.pitch_mm, z_shift_mm=opts.z_shift_mm,
        pixel_size_mm=opts.pixel_size_mm,
        principal_point=opts.principal_point,
        dot_min_area=opts.dot_min_area, dot_max_area=opts.dot_max_area,
        dot_min_circularity=opts.dot_min_circularity,
        order_rms_max_px=opts.order_rms_max_px,
        homography_rms_max_px=opts.homography_rms_max_px,
        skip_bad_images=opts.skip_bad_images,
        huber_delta_px=opts.huber_delta_px,
        lm_max_iter=opts.lm_max_iter,
        lm_verbose=False,          # C 部分只关心结果，不重复打印 LM
        min_images=opts.min_images,
    )

    try:
        res = calibrate_camera("selftest-C", paths, ("s1", "s2"), opts_c)
    except Exception as exc:
        print(f"  [FAIL] calibrate_camera 失败: {exc}")
        return [False]

    if keep_dir:
        dst = Path(keep_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, dst / p.name)
        print(f"  渲染图已复制到: {dst}")

    print("\n  真值 vs 估计：")
    _, _, ts_true, _ = make_views(board, opts.z_shift_mm)
    checks = [
        check("alpha (px/mm)", res.alpha, TRUE_ALPHA, 1.2),
        check("beta  (px/mm)", res.beta, TRUE_BETA, 1.2),
        check("gamma (px/mm)", res.gamma, TRUE_GAMMA, 0.35),
        check("k1 (pixel)", res.k1, TRUE_K1, 0.35, rel=True),
        check("k2 (pixel)", res.k2, TRUE_K2, 1.50, rel=True),
        check_rotation("R_ref", res.R_ref, R_REF, 0.40),
        check_vector("t_ref (mm)", res.t_ref, ts_true[0], 0.015),
        check("重投影 RMS (px)", res.rms, 0.0, 0.40),
    ]
    print(f"  有效图像数 = {res.n_images}, 每图点数 = {res.n_points}")
    return checks


# ============================================================================
# 8. 主程序
# ============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="远心标定自检（与真实标定共用 core 中的同一套算法）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--keep-rendered", default=None,
                    help="把 C 部分渲染的 8 张图复制到该目录")
    ap.add_argument("--no-image-test", action="store_true",
                    help="跳过 B、C，只跑数值链")
    ap.add_argument("--no-e2e", action="store_true",
                    help="跳过 C，只跑 A、B")
    args = ap.parse_args(argv)

    board = BoardSpec(7, 7, PITCH_MM)
    opts = CalibOptions(
        board_nx=board.nx,
        board_ny=board.ny,
        pitch_mm=board.pitch_mm,
        z_shift_mm=ZD_MM,
        pixel_size_mm=PIXEL_SIZE_MM,
        principal_point=(TRUE_U0, TRUE_V0),  # 与真值一致，先隔离主点误差
        huber_delta_px=2.0,
        lm_max_iter=120,
        lm_verbose=True,
        skip_bad_images=False,
        min_images=4,
    )

    all_checks: list[bool] = []

    # ---- A ----
    all_checks += part_a(board, opts, args.seed)

    workdir = Path(tempfile.mkdtemp(prefix="telecentric_selftest_"))
    try:
        if not args.no_image_test:
            # ---- B ----
            all_checks += part_b(board, opts, workdir)
        if not args.no_image_test and not args.no_e2e:
            # ---- C ----
            all_checks += part_c(board, opts, workdir, args.keep_rendered)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    n_pass = sum(1 for c in all_checks if c)
    n_all = len(all_checks)
    print()
    print("=" * 78)
    print(f"  自检汇总: {n_pass}/{n_all} 项通过")
    if n_pass == n_all:
        print("  [PASS] 同一套算法能够从合成数据恢复真值。")
        code = 0
    else:
        print("  [FAIL] 有项目未通过，请查看上面的 FAIL 行。")
        code = 1
    print("=" * 78)
    return code


if __name__ == "__main__":
    sys.exit(main())
