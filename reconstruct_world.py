# -*- coding: utf-8 -*-
"""
双远心相机像素坐标 -> 自定义世界坐标
===============================================================================

输入
----
    LL（左相机，标定数据里的 c2）像素坐标  [u2, v2]
    LR（右相机，标定数据里的 c3）像素坐标  [u3, v3]

先由 calibration_result.json 里的已标定内外参确定世界坐标系，再做双目反算：

    python reconstruct_world.py 500 400 520 390
    python reconstruct_world.py --calib calibration_result.json 500 400 520 390

世界坐标系定义（与需求一致）
----------------------------
    原点 O : 相机主点 (u0,v0) 所对应的三维点。
             默认取 LL 主光线与参考板平面（板 Z=0）的交点，这样标定板
             平面就是世界坐标的 z=0 平面。也可用 --origin 改成 LR 主光线
             与板平面的交点，或两台相机主光线的最小二乘交点。
    z 轴   : LL 的平移方向，即 LL0 -> LL1 的方向。
             在标定板坐标系里就是板 +Z，单位向量 (0,0,1)。
    x 轴   : 两相机光轴所在平面的法向量 n_LL × n_LR，
             再对 z 做正交化，并取指向 LL -> LR 的方向。
    y 轴   : z × x（右手系）。

    三个轴在标定板坐标系里组成正交基，det = +1。

    注意：光轴平面法向与 z 轴不一定严格垂直。程序固定 z 为 LL 平移
    方向，把 x_raw 投影到垂直于 z 的平面（Gram-Schmidt）；x_raw 与
    x 的夹角会在输出里打印。

反算原理
--------
远心相机没有 1/Z 除法。像素去畸变后：

    Xc = (x - gamma*y/beta) / alpha
    Yc = y / beta

而相机坐标与板坐标满足：

    R[0,:] · P + tx = Xc
    R[1,:] · P + ty = Yc

两台相机共 4 个方程、3 个未知数，最小二乘解出板坐标 P。
最后做刚体变换：

    P_world = [x; y; z] · (P - O)

注意
----
1. 依赖 calibration_result.json 里的 `stereo` 段：两台相机的 s1 必须是
   同一板位姿，否则 R_ref 不在同一个板坐标系里，不能做双目标定重建。
2. 标定 JSON 里的相机名是 c2/c3，本程序默认把它们当作 LL/LR；
   可用 --ll-key / --lr-key 改。
3. 若光轴异面，程序会打印最近距离；距离越大，三维精度越差。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================================================================
# 1. 单相机模型
# ============================================================================

@dataclass
class CameraModel:
    """从 calibration_result.json 读出的单台远心相机模型。"""

    name: str
    alpha: float
    beta: float
    gamma: float
    k1: float
    k2: float
    u0: float
    v0: float
    R: np.ndarray      # 3x3，板/世界 -> 相机
    t: np.ndarray      # (tx, ty)，mm

    @classmethod
    def from_json(cls, name: str, d: dict) -> "CameraModel":
        return cls(
            name=name,
            alpha=float(d["alpha_px_per_mm"]),
            beta=float(d["beta_px_per_mm"]),
            gamma=float(d["gamma_px_per_mm"]),
            k1=float(d["k1_pixel"]),
            k2=float(d["k2_pixel"]),
            u0=float(d["u0"]),
            v0=float(d["v0"]),
            R=np.asarray(d["R_ref"], dtype=np.float64),
            t=np.asarray(d["t_ref_mm"], dtype=np.float64).reshape(2),
        )

    # ---- 像素畸变 ----
    def undistort(self, u: float, v: float,
                  iterations: int = 12) -> tuple[float, float]:
        """像素 (u,v) -> 相对主点的未畸变偏移 (x,y)，单位 pixel。"""
        dx = float(u) - self.u0
        dy = float(v) - self.v0
        xu, yu = dx, dy
        for _ in range(iterations):
            r2 = xu * xu + yu * yu
            rad = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            if rad < 1e-9:
                rad = 1e-9
            xu = dx / rad
            yu = dy / rad
        return xu, yu

    def pixel_to_cam_xy(self, u: float, v: float) -> tuple[float, float]:
        """像素 (u,v) -> 相机坐标 (Xc,Yc)，单位 mm。"""
        x, y = self.undistort(u, v)
        Xc = (x - self.gamma * y / self.beta) / self.alpha
        Yc = y / self.beta
        return Xc, Yc

    def project(self, P) -> np.ndarray:
        """板坐标 P=(X,Y,Z) -> 像素 (u,v)，用于验证。"""
        P = np.asarray(P, dtype=np.float64).reshape(3)
        Xc = float(self.R[0] @ P + self.t[0])
        Yc = float(self.R[1] @ P + self.t[1])

        x = self.alpha * Xc + self.gamma * Yc
        y = self.beta * Yc
        r2 = x * x + y * y
        rad = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return np.array([self.u0 + x * rad, self.v0 + y * rad])

    def optical_axis(self) -> tuple[np.ndarray, np.ndarray]:
        """
        返回光轴上的一个点 P0 和单位方向 n（都在板坐标系里）。

        主点 (u0,v0) 对应 Xc=Yc=0，所以光轴满足
            R[0,:]·P + tx = 0
            R[1,:]·P + ty = 0
        取最小范数解作为 P0，方向就是 R 的第三行。
        """
        A = self.R[:2, :]
        b = -self.t
        P0 = A.T @ np.linalg.solve(A @ A.T, b)
        n = self.R[2, :].copy()
        n /= np.linalg.norm(n)
        return P0, n


# ============================================================================
# 2. 双目反算
# ============================================================================

def reconstruct_board_point(cam_ll: CameraModel, cam_lr: CameraModel,
                            uv_ll, uv_lr) -> tuple[np.ndarray, np.ndarray]:
    """
    两台相机的像素坐标 -> 板坐标系三维点。

    返回 (P, residual)：
        P        : (3,) mm
        residual : 4 个平面方程的残差，mm
    """
    rows = []
    rhs = []
    for cam, uv in ((cam_ll, uv_ll), (cam_lr, uv_lr)):
        Xc, Yc = cam.pixel_to_cam_xy(float(uv[0]), float(uv[1]))
        rows.append(cam.R[0])
        rhs.append(Xc - cam.t[0])
        rows.append(cam.R[1])
        rhs.append(Yc - cam.t[1])

    A = np.vstack(rows)                 # 4x3
    b = np.asarray(rhs, dtype=np.float64)
    P, *_ = np.linalg.lstsq(A, b, rcond=None)
    residual = A @ P - b
    return P, residual


def closest_points_on_axes(P2, n2, P3, n3):
    """
    两条直线 P2+s*n2 与 P3+u*n3 的最近点。

    解 min ||(P2+s*n2) - (P3+u*n3)||^2，得到 s,u。
    """
    A = np.column_stack([n2, -n3])
    su, *_ = np.linalg.lstsq(A, P3 - P2, rcond=None)
    s, u = float(su[0]), float(su[1])
    return P2 + s * n2, P3 + u * n3


def axis_skew_distance(cam_ll: CameraModel, cam_lr: CameraModel) -> tuple[float, np.ndarray, np.ndarray]:
    """两光轴的最近距离和最近点。"""
    P2, n2 = cam_ll.optical_axis()
    P3, n3 = cam_lr.optical_axis()
    Q2, Q3 = closest_points_on_axes(P2, n2, P3, n3)
    return float(np.linalg.norm(Q2 - Q3)), Q2, Q3


# ============================================================================
# 3. 世界坐标系
# ============================================================================

@dataclass
class WorldFrame:
    """自定义世界坐标系：原点 + 三个单位轴（都在板坐标系里）。"""

    origin: np.ndarray          # (3,) mm
    x_axis: np.ndarray          # (3,) 板坐标下的单位向量
    y_axis: np.ndarray
    z_axis: np.ndarray
    x_raw: np.ndarray           # 正交化之前的光轴平面法向
    skew_mm: float              # 两光轴最近距离
    n_ll: np.ndarray
    n_lr: np.ndarray
    point_ll: np.ndarray
    point_lr: np.ndarray

    @property
    def axes(self) -> np.ndarray:
        """3x3，行为 x/y/z 轴。"""
        return np.vstack([self.x_axis, self.y_axis, self.z_axis])

    def to_world(self, P) -> np.ndarray:
        """板坐标 -> 世界坐标。"""
        return self.axes @ (np.asarray(P, dtype=np.float64) - self.origin)

    def to_board(self, W) -> np.ndarray:
        """世界坐标 -> 板坐标。"""
        return self.origin + self.axes.T @ np.asarray(W, dtype=np.float64)


def _principal_ray_board_hit(cam: CameraModel) -> np.ndarray:
    """主点光轴与参考板平面（板 Z=0）的交点。"""
    P0, n = cam.optical_axis()
    if abs(float(n[2])) < 1e-12:
        raise ValueError(f"{cam.name} 的光轴与板平面平行，"
                         "无法求主点与板平面的交点")
    s = -float(P0[2] / n[2])
    return P0 + s * n


def build_world_frame(cam_ll: CameraModel, cam_lr: CameraModel,
                      flip_z: bool = False,
                      origin: str = "ll-board") -> WorldFrame:
    """
    按需求构造世界坐标系。

    z = LL 平移方向 = 板 +Z（flip_z=True 时取反）
    x = normalize(n_LL × n_LR)，去掉 z 方向分量，并指向 LL -> LR
    y = z × x

    原点 origin：
        "ll-board" : LL 主光线与参考板平面 Z=0 的交点（默认）
        "lr-board" : LR 主光线与参考板平面 Z=0 的交点
        "stereo"   : 两台相机主光线的最小二乘交点
    """
    # ---- 两条光轴 ----
    P_ll, n_ll = cam_ll.optical_axis()
    P_lr, n_lr = cam_lr.optical_axis()

    # ---- z 轴：标定板 +Z，即 LL0 -> LL1 的平移方向 ----
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if flip_z:
        z = -z

    # ---- x 轴：两光轴所在平面的法向 ----
    x_raw = np.cross(n_ll, n_lr)
    norm = float(np.linalg.norm(x_raw))
    if norm < 1e-9:
        raise ValueError("两相机光轴几乎平行，无法确定光轴平面法向")
    x_raw /= norm

    # 对 z 正交化（光轴平面法向与 z 不一定严格垂直）
    x = x_raw - float(x_raw @ z) * z
    nx = float(np.linalg.norm(x))
    if nx < 1e-9:
        raise ValueError("光轴平面法向与 z 轴几乎平行，无法构造正交基")
    x /= nx

    # 符号：让 x 指向 LL -> LR
    Q_ll, Q_lr = closest_points_on_axes(P_ll, n_ll, P_lr, n_lr)
    baseline = Q_lr - Q_ll
    baseline_perp = baseline - float(baseline @ z) * z
    if float(x @ baseline_perp) < 0.0:
        x = -x

    # ---- y 轴：右手系 ----
    y = np.cross(z, x)
    y /= np.linalg.norm(y)

    # ---- 原点 ----
    if origin == "ll-board":
        O = _principal_ray_board_hit(cam_ll)
    elif origin == "lr-board":
        O = _principal_ray_board_hit(cam_lr)
    elif origin == "stereo":
        O, _ = reconstruct_board_point(
            cam_ll, cam_lr,
            (cam_ll.u0, cam_ll.v0),
            (cam_lr.u0, cam_lr.v0))
    else:
        raise ValueError(f"未知的 origin: {origin}")

    skew, _, _ = axis_skew_distance(cam_ll, cam_lr)

    return WorldFrame(origin=O,
                      x_axis=x, y_axis=y, z_axis=z,
                      x_raw=x_raw, skew_mm=skew,
                      n_ll=n_ll, n_lr=n_lr,
                      point_ll=P_ll, point_lr=P_lr)


# ============================================================================
# 4. 命令行
# ============================================================================

def fmt_vec(v, prec: int = 6) -> str:
    return "[" + ", ".join(f"{float(x):+.{prec}f}" for x in v) + "]"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="双远心相机像素坐标 -> 自定义世界坐标",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("u2", type=float, help="LL 像素 u")
    p.add_argument("v2", type=float, help="LL 像素 v")
    p.add_argument("u3", type=float, help="LR 像素 u")
    p.add_argument("v3", type=float, help="LR 像素 v")
    p.add_argument("--calib", default="calibration_result.json",
                   help="标定结果 JSON")
    p.add_argument("--ll-key", default="c2",
                   help="JSON 中 LL 相机的键名")
    p.add_argument("--lr-key", default="c3",
                   help="JSON 中 LR 相机的键名")
    p.add_argument("--origin", choices=["ll-board", "lr-board", "stereo"],
                   default="ll-board",
                   help="世界原点: ll-board=LL主光线与参考板平面Z=0的交点; "
                        "lr-board=LR主光线与板平面的交点; "
                        "stereo=两台相机主光线的最小二乘交点")
    p.add_argument("--flip-z", action="store_true",
                   help="把 z 轴反向（LL 平移方向取反时用）")
    p.add_argument("--json-out", default=None,
                   help="把本次结果另存为 JSON")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    calib_path = Path(args.calib)
    if not calib_path.exists():
        print(f"[错误] 找不到标定结果: {calib_path}")
        print("       先运行 calibrate_telecentric.py 生成 calibration_result.json")
        return 2

    with open(calib_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "stereo" not in data:
        print("[错误] 标定结果里没有 stereo 段。")
        print("       两台相机的 s1 必须是同一板位姿，才能做双目标定重建。")
        return 2

    cameras = data.get("cameras", {})
    for key in (args.ll_key, args.lr_key):
        if key not in cameras:
            print(f"[错误] 标定结果里没有相机 '{key}'，"
                  f"可用: {', '.join(cameras)}")
            return 2

    cam_ll = CameraModel.from_json(args.ll_key, cameras[args.ll_key])
    cam_lr = CameraModel.from_json(args.lr_key, cameras[args.lr_key])

    try:
        frame = build_world_frame(
            cam_ll, cam_lr,
            flip_z=args.flip_z,
            origin=args.origin)
    except Exception as exc:
        print(f"[错误] 构造世界坐标系失败: {exc}")
        return 2

    u2, v2, u3, v3 = args.u2, args.v2, args.u3, args.v3
    P_board, residual = reconstruct_board_point(
        cam_ll, cam_lr, (u2, v2), (u3, v3))
    P_world = frame.to_world(P_board)

    # 反投影验证
    uv_ll_back = cam_ll.project(P_board)
    uv_lr_back = cam_lr.project(P_board)
    err_ll = float(np.linalg.norm(uv_ll_back - np.array([u2, v2])))
    err_lr = float(np.linalg.norm(uv_lr_back - np.array([u3, v3])))

    print()
    print("=" * 72)
    print("世界坐标系（以下向量都在标定板坐标系里）")
    print("=" * 72)
    print(f"  相机: LL={args.ll_key}, LR={args.lr_key};  "
          f"原点模式={args.origin}")
    print(f"  原点 O   = {fmt_vec(frame.origin)} mm")
    print(f"  x 轴     = {fmt_vec(frame.x_axis)}")
    print(f"  y 轴     = {fmt_vec(frame.y_axis)}")
    print(f"  z 轴     = {fmt_vec(frame.z_axis)}   (LL 平移方向)")
    print(f"  光轴平面法向（正交化前） = {fmt_vec(frame.x_raw)}")

    axis_ang = math.degrees(math.acos(
        float(np.clip(frame.n_ll @ frame.n_lr, -1.0, 1.0))))
    x_corr = math.degrees(math.acos(
        float(np.clip(abs(frame.x_raw @ frame.x_axis), 0.0, 1.0))))
    xraw_z_ang = math.degrees(math.acos(
        float(np.clip(abs(frame.x_raw @ frame.z_axis), 0.0, 1.0))))
    print(f"  两相机光轴夹角 = {axis_ang:.4f} deg")
    print(f"  x_raw 与 z 的夹角 = {xraw_z_ang:.4f} deg; "
          f"正交化后 x 与 x_raw 的夹角 = {x_corr:.4f} deg")
    print(f"  两光轴最近距离 = {frame.skew_mm:.6f} mm")

    ortho = float(np.linalg.norm(frame.axes @ frame.axes.T - np.eye(3)))
    print(f"  基正交性残差 ||A A^T - I|| = {ortho:.3e}, "
          f"det = {np.linalg.det(frame.axes):+.6f}")

    # 标定板平面在自定义世界系里的 z 坐标
    board_plane_z = float(frame.z_axis @ (np.zeros(3) - frame.origin))
    print(f"  标定板平面 Z_板=0 在世界系中的 z = {board_plane_z:+.6f} mm")

    sign_q = max(float(cameras[args.ll_key].get("sign", {}).get("quality", 0.0)),
                 float(cameras[args.lr_key].get("sign", {}).get("quality", 0.0)))
    if sign_q > 0.3:
        print(f"  [警告] s1/s2 符号质量偏差 {sign_q:.3f} > 0.3，"
              "旋转矩阵第三行（光轴方向）可能不可靠："
              "世界系 x 轴、以及 --origin stereo 的原点存在风险；"
              "默认的板平面原点只用 R 的前两行，受符号影响较小")

    print()
    print("=" * 72)
    print("反算结果")
    print("=" * 72)
    print(f"  输入像素: LL=({u2:.3f}, {v2:.3f})  LR=({u3:.3f}, {v3:.3f})")
    print(f"  板坐标 P = {fmt_vec(P_board)} mm")
    print(f"  世界坐标 = {fmt_vec(P_world)} mm")
    print(f"  反投影误差: LL={err_ll:.6f} px, LR={err_lr:.6f} px")
    print(f"  线性方程残差 norm = {np.linalg.norm(residual):.6e} mm")
    print("=" * 72)

    if args.json_out:
        out = {
            "calib_file": str(calib_path),
            "cameras": {"LL": args.ll_key, "LR": args.lr_key},
            "world_frame": {
                "origin_mode": args.origin,
                "origin_board_mm": frame.origin.tolist(),
                "x_axis_board": frame.x_axis.tolist(),
                "y_axis_board": frame.y_axis.tolist(),
                "z_axis_board": frame.z_axis.tolist(),
                "x_raw_board": frame.x_raw.tolist(),
                "optical_axis_skew_mm": frame.skew_mm,
                "optical_axis_angle_deg": axis_ang,
                "x_raw_z_angle_deg": xraw_z_ang,
                "x_orthogonalization_correction_deg": x_corr,
                "board_plane_z_world_mm": board_plane_z,
            },
            "pixel": {"LL": [u2, v2], "LR": [u3, v3]},
            "board_point_mm": P_board.tolist(),
            "world_point_mm": P_world.tolist(),
            "reprojection_error_px": {"LL": err_ll, "LR": err_lr},
        }
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"结果已写入: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
