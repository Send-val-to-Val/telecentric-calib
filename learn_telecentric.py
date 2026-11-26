# -*- coding: utf-8 -*-
"""
远心相机标定 —— 教育版（从零推导 + 可运行）
===============================================================================

这个文件是 core.py 的"教学镜像"，不是生产程序：

  * 生产程序仍然是 calibrate_telecentric.py（真实数据）和
    selftest_telecentric.py（自检），它们调用 core.py；
  * 本文件把 core.py 里的每一步数学单独写成函数，并在运行时
    打印中间量（H、G、L、Ks、符号候选、LM 迭代），方便对照学习；
  * 算法与 core.py 完全一致，只是注释和输出更"上课"。

阅读 / 运行顺序
----------------
    第 0 步   造一组已知真值的合成数据
    第 1 步   远心相机的正向投影模型
    第 2 步   仿射 DLT：从 49 个点对求每张图的 H
    第 3 步   正交性约束：把旋转矩阵的性质变成线性方程
    第 4 步   最小二乘解 L，并回代出 alpha, beta, gamma
    第 5 步   Ks = A^{-1} H：取出每张图的 R 和 t
    第 6 步   旋转矩阵第三列的符号二义性
    第 7 步   用 s1/s2 的已知 Z 位移消歧符号
    第 8 步   r3 = r1 x r2，重建完整旋转矩阵
    第 9 步   LM 联合优化（自实现，解析 Jacobian）
    第 10 步  结果与真值对比

与 core.py 的对应关系
---------------------
    learn_telecentric.py              core.py
    ------------------------------    ------------------------------------
    fit_homography                    fit_homography
    intrinsic_equation_rows           solve_intrinsics 里的 G/rhs 构造
    solve_linear_intrinsics           solve_intrinsics 里的列缩放+lstsq
    intrinsics_from_L                 solve_intrinsics 里的回代
    extrinsics_from_H                 extrinsics_from_H
    third_column_candidates           _base_third_components
    build_R                           build_R
    disambiguate_sign                 disambiguate_signs
    view_terms / jacobian / lm_refine lm_refine（解析 Jacobian + Huber）
    rebuild_all_Rs                    rebuild_Rs

OpenCV 的圆点识别与 7x7 排序在 core.py 的 detect_dots /
find_triangle / order_board_points 中；本文件专注讲"从点对到参数"
这段数学，不重复图像处理部分。

运行：
    python learn_telecentric.py
    python learn_telecentric.py --noise 0.0 --seed 1
    python learn_telecentric.py --quiet        # 只打印结果，不打印教学卡片
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
from dataclasses import dataclass

import numpy as np

# Windows 管道输出统一 UTF-8，避免中文乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================================================================
# 打印小工具
# ============================================================================

def card(title: str, body: str = "") -> None:
    """打印一张"教学卡片"：标题 + 一段推导。"""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    if body:
        print(textwrap.dedent(body).strip())
    print()


def fmt(M, prec: int = 6) -> str:
    """矩阵转成终端里好看的字符串。"""
    return np.array2string(np.asarray(M), precision=prec,
                           suppress_small=True, max_line_width=120)


# ============================================================================
# 第 1 步：旋转与投影的基础工具
# ============================================================================

def skew(w: np.ndarray) -> np.ndarray:
    """
    反对称矩阵 [w]_x。

        [w]_x = [[ 0, -wz,  wy],
                 [ wz,  0, -wx],
                 [-wy, wx,  0 ]]

    它的作用：对任意向量 v，[w]_x v = w × v。
    Rodrigues 公式和 LM 的旋转扰动都要用它。
    """
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz, wy],
                     [wz, 0.0, -wx],
                     [-wy, wx, 0.0]], dtype=np.float64)


def rodrigues(w: np.ndarray) -> np.ndarray:
    """
    Rodrigues 公式：旋转向量 w -> 旋转矩阵 R = exp([w]_x)。

    设 theta = |w|，K = [w/theta]_x，则

        R = I + sin(theta) K + (1 - cos(theta)) K^2

    几何意义：w 的方向是旋转轴，|w| 是绕该轴转过的角度（右手定则）。
    后面 LM 用"左扰动" R <- exp(dw) R 来参数化旋转增量，
    不需要欧拉角，也不会遇到万向锁。
    """
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        # 小角度：exp([w]_x) ≈ I + [w]_x
        return np.eye(3) + skew(w)
    K = skew(w / theta)
    return (np.eye(3)
            + math.sin(theta) * K
            + (1.0 - math.cos(theta)) * (K @ K))


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """
    把近似旋转矩阵投影回 SO(3)：SVD 后取 U V^T，并修正 det = +1。

    为什么需要它：
      * 从 H 反解出的 Rs 带噪声，不严格正交；
      * LM 的旋转增量是数值积分，也会有微小漂移。
    这一步保证输出的 R 满足 R^T R = I、det(R) = +1。
    """
    U, _, Vt = np.linalg.svd(R)
    R2 = U @ Vt
    if np.linalg.det(R2) < 0:
        U[:, -1] *= -1.0
        R2 = U @ Vt
    return R2


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度）：cos θ = (tr(R1^T R2) - 1)/2。"""
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


# ============================================================================
# 第 0 步：真值与合成数据
# ============================================================================

@dataclass(frozen=True)
class CameraTruth:
    """
    一台远心相机的真值。

    alpha, beta, gamma : 内参，单位 pixel/mm
    k1, k2             : 像素制径向畸变
    u0, v0             : 畸变中心（主点），pixel
    """
    alpha: float = 525.61
    beta: float = 525.92
    gamma: float = 0.29
    k1: float = -1.5e-7
    k2: float = 1.0e-13
    u0: float = 512.0
    v0: float = 384.0


@dataclass
class View:
    """一张标定图的合成记录。"""
    name: str
    obj: np.ndarray      # (49,2) 板坐标，mm
    uv: np.ndarray       # (49,2) 观测像素坐标
    R_true: np.ndarray   # 3x3 真值旋转
    t_true: np.ndarray   # (2,) 真值 (tx,ty)，mm


# 标定板：7x7，点距 125 µm
BOARD_NX = 7
BOARD_NY = 7
PITCH_MM = 0.125
ZD_MM = 0.125        # s1 -> s2 沿板法向的位移
NOISE_PX = 0.02      # 圆点中心噪声

# 本程序约定的板坐标系：
#   +X = 图像顺时针序列中的前一个角点方向
#   +Y = 顺时针序列中的后一个角点方向
# 标准视角下即 +X 朝图像下方、+Y 朝图像右方，Z 朝相机，r33 < 0。
R0 = np.array([[0.0, 1.0, 0.0],
               [1.0, 0.0, 0.0],
               [0.0, 0.0, -1.0]], dtype=np.float64)

# 参考位姿：在 R0 上再加一点倾斜，让 r13/r23 不为 0，
# 这样 s1/s2 的 Z 位移才会在图像上产生可观测的像素位移。
R_REF = rodrigues(np.deg2rad([8.0, -6.0, 12.0])) @ R0

# 让板中心落在图像中心附近（相机坐标，mm）
T_TARGET = np.array([0.05, 0.02], dtype=np.float64)

# 8 个位姿：0=s1, 1=s2（同姿态、沿板 Z 平移），其余 6 个绕三轴转动
DELTAS_DEG = [
    (0.0, 0.0, 0.0),        # s1
    (0.0, 0.0, 0.0),        # s2
    (12.0, -8.0, 5.0),
    (-10.0, 14.0, -7.0),
    (18.0, 5.0, 12.0),
    (-15.0, -12.0, 4.0),
    (7.0, 18.0, -10.0),
    (-6.0, -9.0, 15.0),
]


def object_points(nx: int, ny: int, pitch: float) -> np.ndarray:
    """
    49 个圆点的板坐标 (X,Y)，单位 mm，行优先：

        (0,0)          (pitch,0)      ... (6*pitch,0)
        (0,pitch)      ...
        ...

    所有图共用同一套 (X,Y)——因为板的坐标随板一起动，点的"板坐标"不变。
    """
    xs = np.arange(nx, dtype=np.float64) * pitch
    ys = np.arange(ny, dtype=np.float64) * pitch
    return np.array([[x, y] for y in ys for x in xs], dtype=np.float64)


def project(obj: np.ndarray, R: np.ndarray, t: np.ndarray,
            cam: CameraTruth) -> np.ndarray:
    """
    远心相机正向投影（板平面 Z=0）。

    模型（论文 Eq.(8)）：

        [u]       [alpha gamma 0] [r11 r12 tx] [X]
        [v] = A * [0     beta  0] [r21 r22 ty] [Y]
        [1]       [0     0     1] [0   0   1 ] [1]

    展开成标量：

        Xc = r11 X + r12 Y + tx
        Yc = r21 X + r22 Y + ty

        x = alpha Xc + gamma Yc        <- 未畸变的像素偏移
        y = beta  Yc

        u = u0 + x (1 + k1 r^2 + k2 r^4)
        v = v0 + y (1 + k1 r^2 + k2 r^4),   r^2 = x^2 + y^2

    注意：
      * 板的 Z=0，所以 r13/r23 不出现在 Xc/Yc 中；
      * 它们只通过 s2 的平移 t2 = t1 + R[:,2] * zd 影响图像，
        这正是第 7 步消歧符号的原理。
    """
    X = obj[:, 0]
    Y = obj[:, 1]

    Xc = R[0, 0] * X + R[0, 1] * Y + t[0]
    Yc = R[1, 0] * X + R[1, 1] * Y + t[1]

    x = cam.alpha * Xc + cam.gamma * Yc
    y = cam.beta * Yc

    r2 = x * x + y * y
    rad = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2

    return np.column_stack([cam.u0 + x * rad,
                            cam.v0 + y * rad])


def make_dataset(cam: CameraTruth, seed: int, noise: float) -> list[View]:
    """
    生成 8 个位姿的合成观测。

    s2 的构造是关键：
      * 旋转与 s1 完全相同；
      * 平移 t2 = t1 + R[:,2] * zd
        R[:,2] 是板 Z 轴在相机系中的方向。板沿自身法向平移 zd，
        在相机系里就表现为沿 R[:,2] 移动 zd。

    其余视角的平移取 t = T_TARGET - (R @ board_center)[:2]，
    只是为了让板中心始终落在视场中央，与标定算法无关。
    """
    obj = object_points(BOARD_NX, BOARD_NY, PITCH_MM)
    center3 = np.array([(BOARD_NX - 1) * PITCH_MM / 2.0,
                        (BOARD_NY - 1) * PITCH_MM / 2.0,
                        0.0])

    rng = np.random.default_rng(seed)
    views: list[View] = []

    t_s1 = None
    R_s1 = None

    for i, d in enumerate(DELTAS_DEG):
        R = rodrigues(np.deg2rad(np.asarray(d, dtype=np.float64))) @ R_REF

        if i == 0:
            t = T_TARGET - (R @ center3)[:2]
            t_s1 = t.copy()
            R_s1 = R.copy()
        elif i == 1:
            R = R_s1.copy()
            t = t_s1 + R_s1[:2, 2] * ZD_MM
        else:
            t = T_TARGET - (R @ center3)[:2]

        uv = project(obj, R, np.asarray(t, dtype=np.float64), cam)
        uv = uv + rng.normal(0.0, noise, size=uv.shape)

        name = "s1" if i == 0 else ("s2" if i == 1 else f"v{i + 1}")
        views.append(View(name=name, obj=obj.copy(), uv=uv,
                          R_true=R.copy(), t_true=np.asarray(t, dtype=np.float64)))

    return views


# ============================================================================
# 第 2 步：仿射 DLT，逐图求 H
# ============================================================================

def fit_homography(obj: np.ndarray, uv: np.ndarray):
    """
    求单应 H，使得 [u,v,1]^T = H [X,Y,1]^T。

    为什么 H 是仿射的：
      远心镜头是正交投影，没有针孔相机的 1/Z 透视除法。
      板在 Z=0 平面上，投影对 X,Y 是线性的，所以

          u = h11 X + h12 Y + h13
          v = h21 X + h22 Y + h23

      最后一行恒为 (0,0,1)，没有 h31/h32，也没有齐次尺度因子。
      未知数只有 6 个：h11,h12,h13,h21,h22,h23。

    求解方法：
      把 49 个点堆成线性方程组
          [X_i Y_i 1] [h11]   [u_i]
                      [h12] =
                      [h13]
      u 和 v 两组方程互不耦合，可以一起最小二乘。

    数值技巧：
      先把 X,Y,u,v 都减去各自的均值，只解 4 个斜率；
      截距最后用 h13 = mean(u) - h11 mean(X) - h12 mean(Y) 补回。
      这等价于 6 参数最小二乘，但设计矩阵的条件数好得多。
    """
    X, Y = obj[:, 0], obj[:, 1]
    u, v = uv[:, 0], uv[:, 1]

    # ---- 中心化 ----
    Xm, Ym = float(X.mean()), float(Y.mean())
    um, vm = float(u.mean()), float(v.mean())
    dX, dY = X - Xm, Y - Ym
    du, dv = u - um, v - vm

    # ---- 设计矩阵：每个点两行 ----
    #   u 行: [dX, dY, 0,  0 ] * [h11,h12,h21,h22] = du
    #   v 行: [0,  0,  dX, dY] * [h11,h12,h21,h22] = dv
    m = len(X)
    A = np.zeros((2 * m, 4), dtype=np.float64)
    b = np.zeros(2 * m, dtype=np.float64)

    A[0::2, 0] = dX
    A[0::2, 1] = dY
    b[0::2] = du

    A[1::2, 2] = dX
    A[1::2, 3] = dY
    b[1::2] = dv

    # ---- 最小二乘 ----
    # np.linalg.lstsq 解 min ||A s - b||_2；49 个点、4 个未知数，是超定方程。
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    h11, h12, h21, h22 = [float(x) for x in s]

    # ---- 补回截距 ----
    h13 = um - h11 * Xm - h12 * Ym
    h23 = vm - h21 * Xm - h22 * Ym

    H = np.array([[h11, h12, h13],
                  [h21, h22, h23],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

    # 拟合残差：预测像素 - 实测像素
    pred = np.column_stack([h11 * X + h12 * Y + h13,
                            h21 * X + h22 * Y + h23])
    rms = float(np.sqrt(np.mean(np.sum((pred - uv) ** 2, axis=1))))
    return H, rms


# ============================================================================
# 第 3 步：正交性 -> 线性方程
# ============================================================================

def intrinsic_equation_rows(Hs: list[np.ndarray]):
    """
    对每张图的 H，生成一个线性方程。

    推导
    ----
    远心模型是 H = A Ks，其中

        A  = [[alpha, gamma, 0],
              [0,     beta,  0],
              [0,     0,     1]]

        Ks = [[r11, r12, tx],
              [r21, r22, ty],
              [0,   0,   1 ]]

    记 H 的左上 2x2 为 M，A 的左上 2x2 为 B：

        M = B Rs,     B = [[alpha, gamma],
                           [0,     beta ]]
    所以

        Rs = B^{-1} M.

    Rs 是旋转矩阵 R 的左上 2x2。设 R 的两行前两维为 r1_2d, r2_2d，
    第三维为 r13, r23。正交性给出：

        |r1_2d|^2 = 1 - r13^2
        |r2_2d|^2 = 1 - r23^2
        r1_2d . r2_2d = -r13 r23

    于是

        Rs Rs^T - I = [[-r13^2,   -r13 r23],
                       [-r13 r23,  -r23^2 ]]
                    = -v v^T,   v = (r13, r23)

    这是一个秩 1 矩阵，行列式必为 0：

        det(Rs Rs^T - I) = 0.                       (条件)

    （det(Rs^T Rs - I) 与它特征值相同，也等于 0；论文写的是后者。）

    展开
    ----
    记

        M M^T = [[z, y],
                 [y, x]]

    其中
        z = h11^2 + h12^2        （M 第一行模长平方）
        x = h21^2 + h22^2        （M 第二行模长平方）
        y = h11 h21 + h12 h22    （两行点积）
        w = det(M)^2 = (h11 h22 - h12 h21)^2

    再记
        Q = B B^T = [[l2, l4],
                     [l4, l3]]

        l1 = alpha^2 beta^2 = det(Q)
        l2 = alpha^2 + gamma^2
        l3 = beta^2
        l4 = beta gamma

    由 Rs = B^{-1} M：

        Rs Rs^T = B^{-1} M M^T B^{-T}

    对 2x2 矩阵用恒等式 det(P - I) = det(P) - tr(P) + 1：

        det(Rs Rs^T) = det(M)^2 / det(B)^2 = w / l1
        tr(Rs Rs^T)  = tr(Q^{-1} M M^T)
                     = (l3 z - 2 l4 y + l2 x) / l1

    代入 det(Rs Rs^T - I) = 0：

        w/l1 - (l3 z - 2 l4 y + l2 x)/l1 + 1 = 0

    两边乘 l1：

        l1 - l2 x - l3 z + 2 l4 y = -w

    写成矩阵形式：

        [1, -x, -z, 2y] . [l1, l2, l3, l4]^T = -w

    每张图贡献一个方程。未知数 4 个，所以至少需要 4 张图。
    """
    G = []
    rhs = []
    details = []

    for H in Hs:
        h11, h12, _ = H[0]
        h21, h22, _ = H[1]

        z = h11 * h11 + h12 * h12
        x = h21 * h21 + h22 * h22
        y = h11 * h21 + h12 * h22
        w = (h11 * h22 - h12 * h21) ** 2

        G.append([1.0, -x, -z, 2.0 * y])
        rhs.append(-w)
        details.append(dict(x=x, y=y, z=z, w=w))

    return (np.asarray(G, dtype=np.float64),
            np.asarray(rhs, dtype=np.float64),
            details)


def solve_linear_intrinsics(G: np.ndarray, rhs: np.ndarray):
    """
    解 G L = rhs，得到 L = [l1,l2,l3,l4]。

    为什么要做列缩放：
      G 的四列量级差别巨大：
        第 1 列 ~ 1
        第 2、3 列 ~ h^2 ~ 1e5
        第 4 列 ~ h^2 ~ 1e5
      而 rhs ~ w ~ 1e10。
      直接解会让数值小的列被舍入误差淹没。做法：

        令 D = 每一列的 2-范数，Gs = G / D，
        解 Gs Ls = rhs，再还原 L = Ls / D。

      这在数学上与直接解等价，但条件数好得多。
    """
    col = np.linalg.norm(G, axis=0)
    col[col < 1e-12] = 1.0
    Gs = G / col

    Ls, *_ = np.linalg.lstsq(Gs, rhs, rcond=None)
    L = Ls / col

    cond = float(np.linalg.cond(Gs))
    return L, cond


def intrinsics_from_L(L: np.ndarray):
    """
    由 L 回代 alpha, beta, gamma。

        l3 = beta^2                  => beta  = sqrt(l3)
        l4 = beta gamma              => gamma = l4 / beta
        l2 = alpha^2 + gamma^2       => alpha = sqrt(l2 - gamma^2)
                                             = sqrt((l2 l3 - l4^2) / l3)

    其中最后一个等号是把 gamma = l4/beta 代回，避免单独算 gamma 的舍入。
    l1 = alpha^2 beta^2 是冗余的，只用来做一致性检查。
    """
    l1, l2, l3, l4 = [float(x) for x in L]

    beta = math.sqrt(max(l3, 1e-15))
    gamma = l4 / beta
    alpha = math.sqrt(max((l2 * l3 - l4 * l4) / l3, 1e-15))

    consistency = (l2 * l3 - l4 * l4) - l1
    return alpha, beta, gamma, consistency


# ============================================================================
# 第 4 步：Ks = A^{-1} H
# ============================================================================

def extrinsics_from_H(H: np.ndarray, A: np.ndarray):
    """
    已知 H = A Ks，两边左乘 A^{-1}：

        Ks = A^{-1} H

    A^{-1} 的显式形式：

        A^{-1} = [[1/alpha, -gamma/(alpha beta), 0],
                  [0,       1/beta,             0],
                  [0,       0,                  1]]

    算出的 Ks 应该是

        Ks = [[r11, r12, tx],
              [r21, r22, ty],
              [0,   0,   1 ]]

    于是：
        Rs = Ks[:2, :2]   （旋转矩阵左上 2x2）
        t  = Ks[:2, 2]    （tx, ty）
    """
    Ks = np.linalg.inv(A) @ H
    Rs = Ks[:2, :2].copy()
    t = Ks[:2, 2].copy()
    return Ks, Rs, t


# ============================================================================
# 第 5 步：第三列的符号二义性
# ============================================================================

def third_column_candidates(Rs: np.ndarray):
    """
    由 Rs 求 r13, r23 的"基准组合"。

    旋转矩阵的行是单位向量，且互相正交：

        r11^2 + r12^2 + r13^2 = 1   =>  |r13| = sqrt(1 - r11^2 - r12^2)
        r21^2 + r22^2 + r23^2 = 1   =>  |r23| = sqrt(1 - r21^2 - r22^2)

        r1 . r2 = 0
        => r11 r21 + r12 r22 + r13 r23 = 0
        => r13 r23 = -(r11 r21 + r12 r22)

    两个绝对值 + 一个乘积符号，只能确定 (r13, r23) 的两组候选：

        +(b13, b23)   和   -(b13, b23)

    这就是论文说的"符号二义性"。
    单看一张 Z=0 的平面图无法区分它们，必须借助外部信息
    （s1/s2 的已知 Z 位移）。
    """
    r11, r12 = float(Rs[0, 0]), float(Rs[0, 1])
    r21, r22 = float(Rs[1, 0]), float(Rs[1, 1])

    m13 = math.sqrt(max(0.0, 1.0 - r11 * r11 - r12 * r12))
    m23 = math.sqrt(max(0.0, 1.0 - r21 * r21 - r22 * r22))

    prod = -(r11 * r21 + r12 * r22)

    # prod >= 0 说明 r13、r23 同号；否则异号
    b13 = m13
    b23 = m23 if prod >= 0 else -m23

    return b13, b23, prod


def build_R(Rs: np.ndarray, r13: float, r23: float) -> np.ndarray:
    """
    由 Rs、r13、r23 补全 3x3 旋转矩阵。

        r1 = (r11, r12, r13)
        r2 = (r21, r22, r23)
        r3 = r1 x r2

    右手系要求第三行就是前两行的叉积。
    最后再做一次 SVD 正交化，消除数值误差。
    """
    r1 = np.array([Rs[0, 0], Rs[0, 1], r13], dtype=np.float64)
    r2 = np.array([Rs[1, 0], Rs[1, 1], r23], dtype=np.float64)
    r3 = np.cross(r1, r2)
    return orthonormalize(np.vstack([r1, r2, r3]))


# ============================================================================
# 第 6 步：用 s1/s2 的 Z 位移消歧
# ============================================================================

def disambiguate_sign(A: np.ndarray, Rs_s1: np.ndarray,
                      uv_s1: np.ndarray, uv_s2: np.ndarray,
                      zd: float):
    """
    已知：s2 = s1 同一姿态，沿板 Z 轴平移 zd。

    设板点在板坐标里是 (X,Y,0)。s1、s2 的相机坐标为

        P1 = R [X,Y,0]^T + t1
        P2 = R [X,Y,0]^T + t2

    板沿自身 Z 轴平移 zd，等价于

        t2 = t1 + R[:,2] * zd

    其中 R[:,2] = (r13, r23, r33)^T。两式相减：

        Xc2 - Xc1 = r13 zd
        Yc2 - Yc1 = r23 zd

    像素差：

        du = alpha (Xc2-Xc1) + gamma (Yc2-Yc1)
           = (alpha r13 + gamma r23) zd
        dv = beta (Yc2-Yc1)
           = beta r23 zd

    于是可以直接量出：

        r23_meas = dv / (beta zd)
        r13_meas = du/(alpha zd) - (gamma/alpha) r23_meas

    再与第 5 步的两组候选比较：
        score = r13_meas b13 + r23_meas b23
        sigma = +1 (score>=0) 或 -1
    最终 R 的第三列取 sigma * (b13, b23)。
    """
    alpha = float(A[0, 0])
    beta = float(A[1, 1])
    gamma = float(A[0, 1])

    # 用 49 个点位移的中位数，抗个别点匹配错误
    du = float(np.median(uv_s2[:, 0] - uv_s1[:, 0]))
    dv = float(np.median(uv_s2[:, 1] - uv_s1[:, 1]))

    r23_meas = dv / (beta * zd)
    r13_meas = du / (alpha * zd) - (gamma / alpha) * r23_meas

    b13, b23, prod = third_column_candidates(Rs_s1)
    score = r13_meas * b13 + r23_meas * b23
    sigma = 1.0 if score >= 0 else -1.0

    e13 = abs(abs(r13_meas) - abs(b13)) / max(abs(b13), 1e-12)
    e23 = abs(abs(r23_meas) - abs(b23)) / max(abs(b23), 1e-12)
    quality = max(e13, e23)

    return sigma, r13_meas, r23_meas, b13, b23, quality, du, dv


def rebuild_all_Rs(state: "LMState", ref_idx: int,
                   sigma_ref: float) -> list[np.ndarray]:
    """
    LM 之后重建干净的 R 列表。

    为什么 LM 之后还要重建：
      Z=0 的平面点只直接使用 R 的前两列（第三列乘的是板坐标 Z=0）。
      第三列虽然不出现在投影值里，但它由前两列的正交性唯一确定
      （差一个符号），并不是一个可以独立优化的自由参数。
      LM 的旋转更新已经用 orthonormalize 保持正交；这里重建的目的
      是：用优化后的前两列重新补第三列，并统一所有视图的符号。

    符号：
      * 参考图沿用 s1/s2 消歧得到的 sigma_ref；
      * 其他图的两个候选是 (b13,b23,r33) 和 (-b13,-b23,r33)，
        注意 r33 不变（它等于 det(Rs)）。选与参考图第三列点积
        更大的那个，保证所有位姿的 R 在物理上是连续的。
    """
    Rs_ref = state.Rs[ref_idx][:2, :2]
    b13, b23, _ = third_column_candidates(Rs_ref)
    R_ref = build_R(Rs_ref, sigma_ref * b13, sigma_ref * b23)
    n_ref = R_ref[:, 2]

    out = []
    for i, R in enumerate(state.Rs):
        if i == ref_idx:
            out.append(R_ref)
            continue

        Rs = R[:2, :2]
        b13, b23, _ = third_column_candidates(Rs)
        r33 = float(Rs[0, 0] * Rs[1, 1] - Rs[0, 1] * Rs[1, 0])

        # 两个合法候选：只翻转 r13,r23，r33 保持不变
        cand1 = np.array([b13, b23, r33])
        cand2 = np.array([-b13, -b23, r33])
        sig = 1.0 if float(cand1 @ n_ref) >= float(cand2 @ n_ref) else -1.0
        out.append(build_R(Rs, sig * b13, sig * b23))

    return out


# ============================================================================
# 第 7 步：LM 联合优化
# ============================================================================

@dataclass
class LMState:
    """
    LM 的状态。

    共享参数（所有图共用）：
        alpha, beta, gamma, k1, k2

    每图参数：
        Rs : (n,3,3) 每张图的旋转
        ts : (n,2)   每张图的 (tx,ty)

    参数向量 da 的排列：
        [alpha, beta, gamma, k1, k2,
         (wx,wy,wz,tx,ty)_图0,
         (wx,wy,wz,tx,ty)_图1, ...]

    旋转增量用"左扰动"：R_new = exp([w]_x) R。
    这样每张图的旋转只需要 3 个无约束参数，且不会遇到万向锁。
    """
    alpha: float
    beta: float
    gamma: float
    k1: float
    k2: float
    Rs: np.ndarray
    ts: np.ndarray


def view_terms(state: LMState, R: np.ndarray, t: np.ndarray,
               obj: np.ndarray, u0: float, v0: float):
    """
    单张图的正向投影中间量。

    记板点 P = (X,Y,0)。先算

        q = R P = (qx, qy, qz)

    注意 q 不含平移 t。为什么要单独保留 q？
      因为旋转扰动 R <- exp([w]_x) R 作用在"板 -> 相机"的向量上，
      平移 t 不参与旋转。对 w 求导时只需要 q。

    然后

        Xc = qx + tx
        Yc = qy + ty
        x  = alpha Xc + gamma Yc
        y  = beta Yc
        r2 = x^2 + y^2
        rad = 1 + k1 r2 + k2 r2^2
        u  = u0 + x rad
        v  = v0 + y rad

    返回的字典里保留所有中间量，供残差和 Jacobian 共用。
    """
    X = obj[:, 0]
    Y = obj[:, 1]

    qx = R[0, 0] * X + R[0, 1] * Y
    qy = R[1, 0] * X + R[1, 1] * Y
    qz = R[2, 0] * X + R[2, 1] * Y

    Xc = qx + t[0]
    Yc = qy + t[1]

    x = state.alpha * Xc + state.gamma * Yc
    y = state.beta * Yc

    r2 = x * x + y * y
    s = state.k1 + 2.0 * state.k2 * r2          # drad/d(r2)
    rad = 1.0 + state.k1 * r2 + state.k2 * r2 * r2

    u = u0 + x * rad
    v = v0 + y * rad

    return dict(qx=qx, qy=qy, qz=qz,
                Xc=Xc, Yc=Yc, x=x, y=y,
                r2=r2, s=s, rad=rad, u=u, v=v)


def residual_vector(state: LMState, obj: np.ndarray,
                    uvs: list[np.ndarray],
                    u0: float, v0: float) -> np.ndarray:
    """
    所有图、所有点的像素残差，展平成

        [du_00, dv_00, du_01, dv_01, ...]

    其中 du = u_model - u_observed。
    最小二乘要最小化 ||r||^2。
    """
    parts = []
    for R, t, uv in zip(state.Rs, state.ts, uvs):
        q = view_terms(state, R, t, obj, u0, v0)
        parts.append(np.column_stack(
            [q["u"] - uv[:, 0], q["v"] - uv[:, 1]]).ravel())
    return np.concatenate(parts)


def jacobian(state: LMState, obj: np.ndarray,
             uvs: list[np.ndarray],
             u0: float, v0: float):
    """
    解析 Jacobian J = d(residual)/d(parameters)。

    这是全文件最需要耐心的部分。分三块：

    (一) 共享内参 alpha, beta, gamma
    ---------------------------------
    先对 x,y 求偏导。畸变 rad 依赖 r2，而 r2 依赖 x,y：

        d(rad)/dx = 2x (k1 + 2 k2 r2) = 2x s
        d(rad)/dy = 2y s

        du/dx = rad + x * 2x s = rad + 2x^2 s
        du/dy = x * 2y s       = 2xy s
        dv/dx = y * 2x s       = 2xy s
        dv/dy = rad + y * 2y s = rad + 2y^2 s

    再用链式法则：
        x = alpha Xc + gamma Yc,  y = beta Yc

        dXc/dalpha = Xc        dYc/dalpha = 0
        dXc/dbeta  = 0         dYc/dbeta  = Yc
        dXc/dgamma = Yc        dYc/dgamma = 0

        du/dalpha = du/dx * Xc
        dv/dalpha = dv/dx * Xc
        du/dbeta  = du/dy * Yc
        dv/dbeta  = dv/dy * Yc
        du/dgamma = du/dx * Yc
        dv/dgamma = dv/dx * Yc

    (二) 畸变 k1, k2
    -----------------
        u = u0 + x(1 + k1 r2 + k2 r2^2)
        du/dk1 = x r2
        du/dk2 = x r2^2
        dv/dk1 = y r2
        dv/dk2 = y r2^2

    (三) 每图的旋转 w 和 tx, ty
    ---------------------------
    旋转左扰动：R <- exp([w]_x) R。对很小的 w：

        P_new = (I + [w]_x) R P = q + w x q

    所以

        dXc/dw = [0, qz, -qy]
        dYc/dw = [-qz, 0, qx]

    （这是叉积 w x q 的两个分量。）

    再链式到 u,v：

        du/dw = du/dx * dXc/dw + du/dy * dYc/dw
        dv/dw = dv/dx * dXc/dw + dv/dy * dYc/dw

    平移：

        dXc/dtx = 1,  dYc/dtx = 0
        dXc/dty = 0,  dYc/dty = 1

        du/dtx = du/dx * alpha
        dv/dtx = dv/dx * alpha
        du/dty = du/dx * gamma + du/dy * beta
        dv/dty = dv/dx * gamma + dv/dy * beta

    为什么 dYc/dty = 1 会在 x 里产生 gamma 项：
        x = alpha Xc + gamma Yc，Yc 对 ty 的导数是 1。
    """
    m = len(obj)
    n = len(uvs)
    npar = 5 + 5 * n
    J = np.zeros((2 * n * m, npar), dtype=np.float64)
    r = np.zeros(2 * n * m, dtype=np.float64)

    alpha, beta, gamma = state.alpha, state.beta, state.gamma
    k1, k2 = state.k1, state.k2

    for i, (R, t, uv) in enumerate(zip(state.Rs, state.ts, uvs)):
        q = view_terms(state, R, t, obj, u0, v0)

        Xc, Yc = q["Xc"], q["Yc"]
        qx, qy, qz = q["qx"], q["qy"], q["qz"]
        x, y, r2, s, rad = q["x"], q["y"], q["r2"], q["s"], q["rad"]

        # ---- (一) 畸变对 x,y 的导数 ----
        du_dx = rad + 2.0 * x * x * s
        du_dy = 2.0 * x * y * s
        dv_dx = du_dy
        dv_dy = rad + 2.0 * y * y * s

        rows_u = 2 * (i * m + np.arange(m))
        rows_v = rows_u + 1

        # ---- 内参 alpha, beta, gamma ----
        J[rows_u, 0] = du_dx * Xc
        J[rows_v, 0] = dv_dx * Xc

        J[rows_u, 1] = du_dy * Yc
        J[rows_v, 1] = dv_dy * Yc

        J[rows_u, 2] = du_dx * Yc
        J[rows_v, 2] = dv_dx * Yc

        # ---- 畸变 k1, k2 ----
        J[rows_u, 3] = x * r2
        J[rows_v, 3] = y * r2

        J[rows_u, 4] = x * r2 * r2
        J[rows_v, 4] = y * r2 * r2

        # ---- 旋转左扰动 ----
        dx_dw = np.empty((m, 3), dtype=np.float64)
        dx_dw[:, 0] = -gamma * qz
        dx_dw[:, 1] = alpha * qz
        dx_dw[:, 2] = -alpha * qy + gamma * qx

        dy_dw = np.empty((m, 3), dtype=np.float64)
        dy_dw[:, 0] = -beta * qz
        dy_dw[:, 1] = 0.0
        dy_dw[:, 2] = beta * qx

        du_dw = du_dx[:, None] * dx_dw + du_dy[:, None] * dy_dw
        dv_dw = dv_dx[:, None] * dx_dw + dv_dy[:, None] * dy_dw

        c0 = 5 + 5 * i
        J[rows_u, c0:c0 + 3] = du_dw
        J[rows_v, c0:c0 + 3] = dv_dw

        # ---- 平移 tx, ty ----
        J[rows_u, c0 + 3] = du_dx * alpha
        J[rows_v, c0 + 3] = dv_dx * alpha

        J[rows_u, c0 + 4] = du_dx * gamma + du_dy * beta
        J[rows_v, c0 + 4] = dv_dx * gamma + dv_dy * beta

        # ---- 残差 ----
        r[rows_u] = q["u"] - uv[:, 0]
        r[rows_v] = q["v"] - uv[:, 1]

    return J, r


def huber_cost(r: np.ndarray, delta: float) -> float:
    """
    Huber 损失：小残差用平方，大残差用线性。

        rho(e) = 0.5 e^2,            |e| <= delta
                 delta (|e| - 0.5 delta),  |e| > delta

    目的：个别错点（三角形被误当成圆点、反光等）不会因为有巨大的
    平方残差而把整体解拖偏。
    """
    rn = np.linalg.norm(r.reshape(-1, 2), axis=1)
    rho = np.where(rn <= delta,
                   0.5 * rn * rn,
                   delta * (rn - 0.5 * delta))
    return float(np.sum(rho))


def apply_step(state: LMState, dp: np.ndarray) -> LMState | None:
    """
    把参数增量 dp 作用到状态上，返回新状态。

        alpha += dp[0] ... k2 += dp[4]
        R_i <- orthonormalize(exp([w_i]_x) R_i)
        t_i += (dtx, dty)

    如果 alpha 或 beta 变成非正数，这一步不可接受，返回 None。
    """
    new = LMState(state.alpha + float(dp[0]),
                  state.beta + float(dp[1]),
                  state.gamma + float(dp[2]),
                  state.k1 + float(dp[3]),
                  state.k2 + float(dp[4]),
                  state.Rs.copy(),
                  state.ts.copy())

    if new.alpha <= 1e-6 or new.beta <= 1e-6:
        return None

    n = len(new.Rs)
    for i in range(n):
        c0 = 5 + 5 * i
        dw = dp[c0:c0 + 3]
        new.Rs[i] = orthonormalize(rodrigues(dw) @ state.Rs[i])
        new.ts[i] = state.ts[i] + dp[c0 + 3:c0 + 5]

    return new


def lm_refine(state: LMState, obj: np.ndarray,
              uvs: list[np.ndarray], u0: float, v0: float,
              huber_delta: float = 2.0,
              max_iter: int = 100,
              verbose: bool = True):
    """
    Levenberg-Marquardt 联合优化。

    目标函数
    --------
        min  sum_i rho( ||p_model - p_observed|| )

    LM 每轮的线性化
    ---------------
    在当前参数处算 J 和残差 r，解

        (J^T W J + lambda * I) dp = -J^T W r

    然后试一步：
      * 代价下降 -> 接受，lambda 减小（更像 Gauss-Newton，收敛快）；
      * 代价上升 -> 拒绝，lambda 增大（更像梯度下降，步子更稳）。

    两个工程细节
    ------------
    1) Huber 权：每个点的 u/v 两个残差用同一个权重
           w = 1            (||r_i|| <= delta)
           w = delta/||r_i|| (否则)
       实际求解时把 J 和 r 的每一行乘 sqrt(w)。

    2) 列缩放：参数量级差距巨大
           alpha ~ 500, k1 ~ 1e-7, k2 ~ 1e-13
       若直接解，Hessian 会严重病态。做法：
           D_j = ||J[:,j]||,  Js = J / D
       在缩放后的参数空间里解 dp_s，再 dp = dp_s / D。
       这与内参方程里的列归一化是同一个思想。
    """
    n = len(uvs)
    npar = 5 + 5 * n

    r = residual_vector(state, obj, uvs, u0, v0)
    cost = huber_cost(r, huber_delta)
    lam = 1e-3

    if verbose:
        print(f"  LM 初始 Huber 代价 = {cost:.6f}")

    for it in range(max_iter):
        J, r = jacobian(state, obj, uvs, u0, v0)

        # ---- Huber 权重 ----
        rn = np.linalg.norm(r.reshape(-1, 2), axis=1)
        w = np.ones_like(rn)
        mask = rn > huber_delta
        w[mask] = huber_delta / rn[mask]
        sw = np.sqrt(np.repeat(w, 2))

        Jw = J * sw[:, None]
        rw = r * sw

        # ---- 列缩放 ----
        D = np.linalg.norm(Jw, axis=0)
        D[D < 1e-12] = 1.0
        Js = Jw / D

        Hn = Js.T @ Js
        g = Js.T @ rw

        old_cost = cost
        accepted = False

        for _ in range(10):
            try:
                step_s = np.linalg.solve(
                    Hn + lam * np.eye(npar, dtype=np.float64), -g)
            except np.linalg.LinAlgError:
                step_s = np.linalg.lstsq(
                    Hn + lam * np.eye(npar, dtype=np.float64),
                    -g, rcond=None)[0]

            dp = step_s / D
            cand = apply_step(state, dp)
            if cand is None:
                lam *= 10.0
                continue

            rc = residual_vector(cand, obj, uvs, u0, v0)
            cc = huber_cost(rc, huber_delta)

            if cc < cost:
                state = cand
                cost = cc
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                break

            lam *= 10.0
            if lam > 1e12:
                break

        if not accepted:
            if verbose:
                print(f"  第 {it:3d} 轮：无法继续下降，停止。")
            break

        if verbose and (it % 5 == 0 or it == 0):
            print(f"  第 {it:3d} 轮：Huber 代价 = {cost:.6f}, "
                  f"lambda = {lam:.2e}")

        if abs(old_cost - cost) < 1e-10 * max(1.0, old_cost):
            if verbose:
                print(f"  第 {it:3d} 轮：代价变化 < 1e-10，收敛。")
            break

    return state, cost


def reprojection_stats(state: LMState, obj: np.ndarray,
                       uvs: list[np.ndarray],
                       u0: float, v0: float):
    """最终重投影误差（真实像素误差，不带 Huber 权重）。"""
    r = residual_vector(state, obj, uvs, u0, v0)
    n, m = len(uvs), len(obj)
    r3 = r.reshape(n, m, 2)
    err = np.linalg.norm(r3, axis=2)
    return dict(
        rms=float(np.sqrt(np.mean(err ** 2))),
        mean_u=float(r3[:, :, 0].mean()),
        std_u=float(r3[:, :, 0].std()),
        mean_v=float(r3[:, :, 1].mean()),
        std_v=float(r3[:, :, 1].std()),
        max_err=float(err.max()),
    )


# ============================================================================
# 主流程：把上面每一步串起来
# ============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="远心标定数学教学版：从合成数据一步步走到内参/外参")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--noise", type=float, default=NOISE_PX,
                    help="圆点中心高斯噪声标准差 (px)")
    ap.add_argument("--quiet", action="store_true",
                    help="不打印教学卡片和中间量")
    args = ap.parse_args(argv)

    teach = not args.quiet
    cam = CameraTruth()

    # ------------------------------------------------------------------
    # 第 0 步：合成数据
    # ------------------------------------------------------------------
    if teach:
        card("第 0 步：合成已知真值的数据", """
        真值：
            alpha = 525.61 px/mm, beta = 525.92 px/mm, gamma = 0.29 px/mm
            k1 = -1.5e-7, k2 = 1.0e-13 (像素制)
            (u0,v0) = (512,384)

        生成 8 个位姿，每个位姿 49 个圆点：
            s1  参考位姿
            s2  与 s1 同姿态，沿板法向平移 125 um
            v3..v8  绕相机三轴旋转 ±15 度左右

        加 0.02 px 高斯噪声，模拟椭圆拟合的中心误差。
        """)

    views = make_dataset(cam, seed=args.seed, noise=args.noise)
    print(f"生成 {len(views)} 张合成图，每张 {len(views[0].obj)} 个点，"
          f"噪声 sigma={args.noise} px\n")

    obj = views[0].obj
    uvs = [v.uv for v in views]

    # ------------------------------------------------------------------
    # 第 1 步：正向模型（只做说明）
    # ------------------------------------------------------------------
    if teach:
        card("第 1 步：远心相机的正向投影模型", """
        正交投影 + 平面板 Z=0：

            Xc = r11 X + r12 Y + tx
            Yc = r21 X + r22 Y + ty
            x  = alpha Xc + gamma Yc
            y  = beta Yc
            u  = u0 + x (1 + k1 r^2 + k2 r^4)
            v  = v0 + y (1 + k1 r^2 + k2 r^4)

        这 5 行就是整个标定要反演的模型。
        标定的任务：只给 (X,Y) 和 (u,v)，反求
            alpha, beta, gamma, k1, k2, R, t
        """)

    # ------------------------------------------------------------------
    # 第 2 步：仿射 DLT
    # ------------------------------------------------------------------
    if teach:
        card("第 2 步：仿射 DLT，逐图求 H", """
        对一张图，投影是仿射的：

            u = h11 X + h12 Y + h13
            v = h21 X + h22 Y + h23

        未知数 6 个。49 个点给出 98 个方程，超定最小二乘。

        数值上先中心化，只解 4 个斜率，最后补截距。
        """)

    Hs = []
    for v in views:
        H, h_rms = fit_homography(v.obj, v.uv)
        Hs.append(H)
        print(f"  {v.name:>3s}: H RMS = {h_rms:.4f} px")

    if teach:
        print("\n  以 s1 为例：")
        print(fmt(Hs[0]))
        print("\n  注意：H RMS 约 0.5 px，而最终模型 RMS 约 0.03 px。")
        print("  仿射 H 无法表达径向畸变，所以 H 只是初值；")
        print("  畸变项和 LM 在第 9 步才加入。")

    # ------------------------------------------------------------------
    # 第 3 步：正交性 -> 线性方程
    # ------------------------------------------------------------------
    if teach:
        card("第 3 步：把旋转矩阵的正交性变成线性方程", """
        记 M = H 的左上 2x2，B = A 的左上 2x2：

            M = B Rs,      Rs = B^{-1} M

        Rs 是旋转矩阵 R 的左上 2x2。旋转矩阵的行正交且单位长：

            |r1_2d|^2 = 1 - r13^2
            |r2_2d|^2 = 1 - r23^2
            r1_2d . r2_2d = -r13 r23

        于是

            Rs Rs^T - I = -[r13, r23]^T [r13, r23]

        是秩 1 矩阵，行列式为 0：

            det(Rs Rs^T - I) = 0

        展开后每张图得到一个线性方程：

            [1, -x, -z, 2y] . [l1,l2,l3,l4]^T = -w

        其中（M M^T = [[z,y],[y,x]]）：

            x = h21^2 + h22^2
            y = h11 h21 + h12 h22
            z = h11^2 + h12^2
            w = (h11 h22 - h12 h21)^2

            l1 = alpha^2 beta^2
            l2 = alpha^2 + gamma^2
            l3 = beta^2
            l4 = beta gamma

        4 个未知数，每张图 1 个方程 => 至少 4 张图。
        """)

    G, rhs, details = intrinsic_equation_rows(Hs)

    if teach:
        print("  各图中间量 x,y,z,w：")
        for v, d in zip(views, details):
            print(f"    {v.name:>3s}: x={d['x']:.6e}  y={d['y']:.6e}  "
                  f"z={d['z']:.6e}  w={d['w']:.6e}")
        print("\n  堆叠后的 G（每行一个方程）：")
        print(fmt(G))
        print("\n  rhs = -w:")
        print(fmt(rhs.reshape(-1, 1)))

    # ------------------------------------------------------------------
    # 第 4 步：解 L，回代内参
    # ------------------------------------------------------------------
    L, cond = solve_linear_intrinsics(G, rhs)
    alpha0, beta0, gamma0, consistency = intrinsics_from_L(L)

    if teach:
        card("第 4 步：最小二乘解 L，回代 alpha,beta,gamma", f"""
        L = [l1, l2, l3, l4]

        回代：
            beta  = sqrt(l3)
            gamma = l4 / beta
            alpha = sqrt((l2 l3 - l4^2) / l3)

        列缩放后的条件数 cond(Gs) = {cond:.3e}
        """)

    print(f"  L = {fmt(L.reshape(-1, 1)).strip()}")
    print(f"  线性解: alpha={alpha0:.6f}, beta={beta0:.6f}, "
          f"gamma={gamma0:.6f}")
    print(f"  真值  : alpha={cam.alpha:.6f}, beta={cam.beta:.6f}, "
          f"gamma={cam.gamma:.6f}")
    print(f"  l1 一致性残差 = {consistency:.3e}")

    if teach:
        print("\n  注意：线性解与真值差约 0.7%。")
        print("  原因是 H 已经被径向畸变污染；这一步只提供初值，")
        print("  第 9 步的 LM 会把 alpha/beta/gamma 拉回真值。")

    A = np.array([[alpha0, gamma0, 0.0],
                  [0.0, beta0, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

    # ------------------------------------------------------------------
    # 第 5 步：Ks
    # ------------------------------------------------------------------
    if teach:
        card("第 5 步：Ks = A^{-1} H，取出每张图的 R 和 t", """
        A^{-1} = [[1/alpha, -gamma/(alpha beta), 0],
                  [0,       1/beta,             0],
                  [0,       0,                  1]]

        Ks 的左上 2x2 是 R 的前两列，右上 2x1 是 (tx,ty)。
        """)

    Ks_list, Rs_list, ts_list = [], [], []
    for H in Hs:
        Ks, Rs, t = extrinsics_from_H(H, A)
        Ks_list.append(Ks)
        Rs_list.append(Rs)
        ts_list.append(t)

    print("  s1 的 Ks =")
    print(fmt(Ks_list[0]))
    print("  s1 的 Rs（应接近正交）= ")
    print(fmt(Rs_list[0]))
    print(f"  s1 的 t = ({ts_list[0][0]:+.6f}, {ts_list[0][1]:+.6f}) mm")
    print(f"  真值 t  = ({views[0].t_true[0]:+.6f}, "
          f"{views[0].t_true[1]:+.6f}) mm")

    # ------------------------------------------------------------------
    # 第 6 步：第三列的两个候选
    # ------------------------------------------------------------------
    b13, b23, prod = third_column_candidates(Rs_list[0])

    if teach:
        card("第 6 步：旋转矩阵第三列的符号二义性", f"""
        由 Rs 的两个行向量可以算出：

            |r13| = {abs(b13):.6f}
            |r23| = {abs(b23):.6f}
            r13*r23 = {prod:+.6f}

        两个绝对值 + 乘积符号，只能确定两组候选：

            +(b13, b23) = ({b13:+.6f}, {b23:+.6f})
            -(b13, b23) = ({-b13:+.6f}, {-b23:+.6f})

        单看一张 Z=0 的图无法区分。必须用 s1/s2 的已知 Z 位移。
        """)

    # ------------------------------------------------------------------
    # 第 7 步：s1/s2 消歧
    # ------------------------------------------------------------------
    if teach:
        card("第 7 步：用 s1/s2 的 125 um 位移消歧", """
        s2 与 s1 同姿态，只是沿板 Z 轴平移 zd：

            t2 = t1 + R[:,2] zd

        像素差：

            du = (alpha r13 + gamma r23) zd
            dv = beta r23 zd

        所以：

            r23_meas = dv / (beta zd)
            r13_meas = du/(alpha zd) - (gamma/alpha) r23_meas
        """)

    i1, i2 = 0, 1  # s1, s2
    sigma, r13m, r23m, bb13, bb23, quality, du, dv = disambiguate_sign(
        A, Rs_list[i1], uvs[i1], uvs[i2], ZD_MM)

    print(f"  s1/s2 像素位移中位数: du={du:+.6f} px, dv={dv:+.6f} px")
    print(f"  实测 r13={r13m:+.6f}, r23={r23m:+.6f}")
    print(f"  候选 ±(b13,b23) = ±({bb13:+.6f}, {bb23:+.6f})")
    print(f"  选定 sigma = {sigma:+.0f}, 符号质量偏差 = {quality:.4f}")

    # ------------------------------------------------------------------
    # 第 8 步：重建 s1 的 R
    # ------------------------------------------------------------------
    R_ref = build_R(Rs_list[i1], sigma * bb13, sigma * bb23)

    if teach:
        card("第 8 步：r3 = r1 x r2，补全旋转矩阵", """
        r1 = (r11, r12, r13)
        r2 = (r21, r22, r23)
        r3 = r1 x r2

        右手系要求第三行等于前两行的叉积，最后用 SVD 投影回 SO(3)。
        """)

    print("  s1 重建的 R =")
    print(fmt(R_ref))
    print(f"  与真值 R 的夹角 = "
          f"{rotation_angle_deg(R_ref, views[i1].R_true):.6f} deg")
    print(f"  r33 = {R_ref[2, 2]:+.6f}（预期 < 0，板法向朝相机）")

    # ------------------------------------------------------------------
    # 第 9 步：为每张图构造 R 初值，然后 LM
    # ------------------------------------------------------------------
    n_ref = R_ref[:, 2]
    R_init = []
    for i, Rs in enumerate(Rs_list):
        if i == i1:
            R_init.append(R_ref.copy())
            continue

        b13i, b23i, _ = third_column_candidates(Rs)
        r33i = float(Rs[0, 0] * Rs[1, 1] - Rs[0, 1] * Rs[1, 0])
        cand1 = np.array([b13i, b23i, r33i])
        cand2 = np.array([-b13i, -b23i, r33i])
        sig = 1.0 if float(cand1 @ n_ref) >= float(cand2 @ n_ref) else -1.0
        R_init.append(build_R(Rs, sig * b13i, sig * b23i))

    state = LMState(alpha0, beta0, gamma0, 0.0, 0.0,
                    np.asarray(R_init, dtype=np.float64),
                    np.asarray(ts_list, dtype=np.float64))

    if teach:
        card("第 9 步：LM 联合优化", """
        优化参数：
            alpha, beta, gamma, k1, k2     （所有图共享）
            每张图：R 的 3 个扰动参数 w，以及 tx, ty

        目标：
            min sum rho( ||p_model - p_observed|| )

        rho 是 Huber 损失，抑制个别错点。

        线性化后解：
            (J^T W J + lambda I) dp = -J^T W r

        其中：
            J 有解析表达式（见 jacobian 函数）
            W 是 Huber 权重
            lambda 是阻尼：接受一步就减小，失败就增大

        另外做了列缩放，否则 alpha~500 和 k2~1e-13 无法放在同一个
        Hessian 里求解。

        注意：Z=0 的平面点只直接使用 R 的前两列（第三列乘的是板坐标
        Z=0）。第三列不进入投影值，但它由前两列的正交性唯一确定
        （差一个符号），不是独立的自由参数。优化完后用
        rebuild_all_Rs 按正交性重新补第三列并统一符号。
        """)

    state, final_cost = lm_refine(state, obj, uvs, cam.u0, cam.v0,
                                  huber_delta=2.0, max_iter=100,
                                  verbose=True)

    # ------------------------------------------------------------------
    # 第 10 步：重建 R、统计误差、与真值对比
    # ------------------------------------------------------------------
    R_final = rebuild_all_Rs(state, i1, sigma)
    stats = reprojection_stats(state, obj, uvs, cam.u0, cam.v0)

    A_final = np.array([[state.alpha, state.gamma, 0.0],
                        [0.0, state.beta, 0.0],
                        [0.0, 0.0, 1.0]], dtype=np.float64)

    if teach:
        card("第 10 步：结果", """
        优化后的内参和参考位姿 R 如下。
        再把真值放在旁边，检验这套数学是否真的能反演出参数。
        """)

    print("最终内参 A =")
    print(fmt(A_final))
    print("\n最终 R（s1 参考位姿）= ")
    print(fmt(R_final[i1]))

    print("\n真值 vs 估计")
    print("-" * 68)
    print(f"  alpha : {state.alpha:12.6f}   (真值 {cam.alpha:.6f}, "
          f"误差 {state.alpha - cam.alpha:+.6f})")
    print(f"  beta  : {state.beta:12.6f}   (真值 {cam.beta:.6f}, "
          f"误差 {state.beta - cam.beta:+.6f})")
    print(f"  gamma : {state.gamma:12.6f}   (真值 {cam.gamma:.6f}, "
          f"误差 {state.gamma - cam.gamma:+.6f})")
    print(f"  k1    : {state.k1:12.6e}   (真值 {cam.k1:.6e})")
    print(f"  k2    : {state.k2:12.6e}   (真值 {cam.k2:.6e})")
    print(f"  R 夹角: {rotation_angle_deg(R_final[i1], views[i1].R_true):.6f} deg")
    print(f"  t     : ({state.ts[i1][0]:+.6f}, {state.ts[i1][1]:+.6f}) mm")
    print(f"  真值 t: ({views[i1].t_true[0]:+.6f}, "
          f"{views[i1].t_true[1]:+.6f}) mm")
    print(f"  重投影 RMS : {stats['rms']:.6f} px  "
          f"(max {stats['max_err']:.6f} px)")
    print(f"  最终 Huber 代价: {final_cost:.6f}")
    print("-" * 68)

    print("\n说明：这只是教学版。真实图像请用 calibrate_telecentric.py，")
    print("      它调用 core.py，数学链与这里完全一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
