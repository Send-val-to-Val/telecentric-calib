# -*- coding: utf-8 -*-
"""
远心相机标定共享算法核心（c2 / c3 通用）
===============================================================================

本文件只放"算法"，不放数据路径。两个可独立运行的程序分别是：

    calibrate_telecentric.py   从真实图像文件夹导入数据并标定
    selftest_telecentric.py    用同一套函数做合成数据自检

算法来源
--------
主源：Z. Chen, H. Liao, X. Zhang,
      "Telecentric stereo micro-vision system: Calibration method and
       experiments", Optics and Lasers in Engineering 57 (2014) 82-92.
      文件：1-s2.0-S0143816614000220-main.pdf

符号与流程同时参考本文件夹的：
    标定实验步骤.tex
    外参Ks说明.tex
    面向显微注射的复合微视觉对准方法与实验研究.pdf（硕士论文表 5-3）

远心相机模型（论文 Eq.(8)）
----------------------------
    [u]       [alpha  gamma  0] [r11 r12 tx] [X]
    [v] = A * [  0    beta   0] [r21 r22 ty] [Y] ,  A = 内参
    [1]       [  0     0     1] [ 0   0   1] [1]

因为物方远心镜头是正交投影：
  1) 等式左边没有针孔相机那样的任意尺度因子；
  2) 单应矩阵 H 的最后一行恒为 (0,0,1)；
  3) 平面标定板 Z=0 时，投影对 X、Y 是仿射的，所以 H 只有 6 个自由度；
  4) tz 不可观测（正交投影与沿光轴的平移无关）。

求解链（与论文 Eq.(9)-(25) 对应）
----------------------------------
  步骤 1  每张图用仿射 DLT 求 H
  步骤 2  由 det(Rs^T Rs - I)=0 堆叠 n 张图，线性最小二乘解
          L = [alpha^2*beta^2, alpha^2+gamma^2, beta^2, beta*gamma]^T
  步骤 3  Ks = A^{-1} H，取 Rs = Ks 左上 2x2，t = Ks 右上 2x1
  步骤 4  由 Rs 的正交性得 |r13|、|r23|，再用 s1/s2 图像对和已知 Z 位移
          按 Eq.(25) 消歧符号，补全每张图的 R
  步骤 5  以线性解为初值，用 numpy 自己实现的 LM 联合优化
          alpha, beta, gamma, k1, k2 以及每张图的 R、tx、ty

坐标与量纲约定
--------------
  * 标定板 X/Y 单位：mm；像素 u/v 单位：pixel。
  * 因此 alpha、beta、gamma 的单位是 pixel/mm。
  * 放大倍数 m = alpha * 像元尺寸(mm)，例如 525 px/mm * 0.00375 mm = 1.969。
  * 畸变采用论文 Eq.(7) 的径向模型：
        u~ = u0 + x * (1 + k1*r^2 + k2*r^4)
        v~ = v0 + y * (1 + k1*r^2 + k2*r^4)
    其中 x=u-u0, y=v-v0, r^2=x^2+y^2，x/y 用像素。
    所以本程序输出的 k1/k2 是"像素制"；同时会换算一份"毫米制"便于和论文对照。
  * 主点/畸变中心 (u0,v0) 默认取图像中心，可在配置里改。远心模型无法从
    平面标定板唯一辨识主点，论文也是把它当作畸变中心固定下来的。
"""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


# ============================================================================
# 1. 通用工具
# ============================================================================

def log(msg: str = "") -> None:
    """统一输出，flush=True 保证在终端里按顺序看到每一步。"""
    print(msg, flush=True)


IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def natural_sort_key(path: Path):
    """自然排序：让 2.bmp 排在 10.bmp 前面，而不是按字符串排成 10, 2。"""
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r"(\d+)", path.name)]


def list_images(directory: str | Path) -> list[Path]:
    """列出文件夹内所有支持的图像，并按自然顺序排序。"""
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"图像文件夹不存在: {d}")
    files = [p for p in d.iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files.sort(key=natural_sort_key)
    return files


def imread_unicode(path: str | Path,
                   flags: int = cv2.IMREAD_GRAYSCALE) -> np.ndarray:
    """
    支持中文/非 ASCII 路径的读图。

    Windows 上 cv2.imread 把路径字符串按当前 ANSI 代码页（简体中文系统
    是 GBK）解释，而 Python 传给它的其实是 UTF-8 字节，于是 "微视觉"
    被解成 "寰瑙" 之类的乱码，文件打不开、imread 静默返回 None。
    这里先用 numpy 按 Python 的 Unicode 路径语义读出字节，再交给
    cv2.imdecode 解码，绕开 OpenCV 自己的路径转换。
    """
    p = Path(path)
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
    except OSError as exc:
        raise IOError(f"无法读取图像（路径或格式错误）: {p}") from exc
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise IOError(f"无法读取图像（路径或格式错误）: {p}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    """支持中文/非 ASCII 路径的写图，原理同 imread_unicode。"""
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix, img)
    if not ok:
        return False
    buf.tofile(str(p))
    return True


def read_gray(path: Path) -> np.ndarray:
    """以灰度方式读图。标定只需要灰度。"""
    return imread_unicode(path, cv2.IMREAD_GRAYSCALE)


# ============================================================================
# 2. 配置与数据结构
# ============================================================================

@dataclass
class CalibOptions:
    """一次标定需要的全部可调参数。数据路径不在这里，见入口程序。"""

    # ---- 标定板 ----
    board_nx: int = 7               # 圆点列数
    board_ny: int = 7               # 圆点行数
    pitch_mm: float = 0.125         # 相邻圆点间距，mm（米制尺度真值）
    z_shift_mm: float = 0.125       # s1 -> s2 沿板 Z 轴的已知位移，mm（论文用 125 µm）

    # ---- 相机 ----
    pixel_size_mm: float = 0.00375  # 像元尺寸，mm（用于把 alpha 换算成光学放大倍数）
    principal_point: Optional[tuple[float, float]] = None  # (u0,v0)，None=图像中心

    # ---- 圆点检测 ----
    dot_min_area: Optional[float] = None    # None=自动估计
    dot_max_area: Optional[float] = None    # None=自动估计
    dot_min_circularity: float = 0.55       # 轮廓圆度下限（4*pi*A/P^2）
    # 椭圆长短轴比下限。板倾斜很大时圆点会变成明显椭圆
    # （例如双相机夹角 84° 时，一台相机可能看到 ~2:1 的椭圆），
    # 这时把它降到 0.35 左右，否则圆点会被当成非圆轮廓丢掉。
    dot_min_axis_ratio: float = 0.55

    # ---- 质量门槛 ----
    order_rms_max_px: float = 2.0       # 7x7 网格排序/四角单应的允许 RMS
    homography_rms_max_px: float = 3.0  # 单张图仿射 DLT 的允许 RMS
    skip_bad_images: bool = True        # 单张图失败时跳过；False 则直接报错
    min_images: int = 4                 # 论文：至少 4 张绕三轴充分旋转的图

    # ---- 非线性优化 ----
    huber_delta_px: float = 2.0         # Huber 抗差阈值，px
    lm_max_iter: int = 120              # LM 最大迭代次数
    lm_verbose: bool = True             # 是否打印 LM 每轮代价

    # ---- 输出/调试 ----
    debug_dir: Optional[str] = None     # 非 None 时把识别结果画出来存到该目录
    order_override_json: Optional[str] = None  # 三角形识别失败时的人工角点覆盖表

    # ---- 双目关系 ----
    assume_common_reference: bool = True  # c2/c3 的 s1 是否同一板位姿（同时拍到）


@dataclass(frozen=True)
class BoardSpec:
    """7x7 圆点标定板的几何定义。"""

    nx: int = 7
    ny: int = 7
    pitch_mm: float = 0.125

    @property
    def n_points(self) -> int:
        return self.nx * self.ny

    def object_points(self) -> np.ndarray:
        """
        返回 49 个圆点在"板坐标系"下的 (X,Y)，单位 mm。

        约定：
          X = 列号 * pitch
          Y = 行号 * pitch
        排列顺序为行优先（Y 外层、X 内层），后续所有图都用这同一个顺序。
        原点 (0,0) 对应三角形标记所在的那个网格角点；+X/+Y 由三角形角和
        顺时针约定固定（见 order_board_points）。
        """
        xs = np.arange(self.nx, dtype=np.float64) * self.pitch_mm
        ys = np.arange(self.ny, dtype=np.float64) * self.pitch_mm
        return np.array([[x, y] for y in ys for x in xs], dtype=np.float64)


@dataclass
class ViewRecord:
    """一张标定图的记录：板坐标、像素坐标、单应、初步外参。"""

    name: str
    path: Optional[Path]
    obj_xy: np.ndarray                  # (N,2) mm，板坐标
    img_uv: np.ndarray                  # (N,2) pixel，已按同一顺序排列
    image_size: tuple[int, int]         # (width, height)
    H: Optional[np.ndarray] = None      # 3x3 单应
    h_rms: float = float("nan")         # DLT 拟合 RMS
    Rs: Optional[np.ndarray] = None     # 2x2 旋转左上块
    t: Optional[np.ndarray] = None      # (tx,ty) mm
    order_rms: float = float("nan")     # 网格排序 RMS
    triangle_corner: int = -1           # 三角形角点在顺时针四角中的序号
    triangle_method: str = ""           # 三角形检测方法


@dataclass
class CalibResult:
    """单台相机最终标定结果。"""

    camera_name: str
    image_names: list[str]
    pair_names: Optional[tuple[str, str]]
    pair_indices: Optional[tuple[int, int]]
    n_images: int
    n_points: int
    A: np.ndarray                      # 3x3 内参
    alpha: float
    beta: float
    gamma: float
    k1: float
    k2: float
    u0: float
    v0: float
    R_ref: np.ndarray                  # 参考位姿（s1）世界->相机的旋转
    t_ref: np.ndarray                  # 参考位姿的 (tx,ty)，mm
    ref_index: int
    R_all: list[np.ndarray]
    t_all: np.ndarray
    zd: float
    rms: float
    mean_u: float
    std_u: float
    mean_v: float
    std_v: float
    max_err: float
    per_image_rms: list[float]
    H_cond: float
    sign_sigma: float
    r13_meas: float
    r23_meas: float
    sign_quality: float


@dataclass
class LMState:
    """LM 优化过程中的全部状态量。"""

    alpha: float
    beta: float
    gamma: float
    k1: float
    k2: float
    Rs: np.ndarray      # (n,3,3) 每张图的 R
    ts: np.ndarray      # (n,2) 每张图的 (tx,ty)，单位 mm


# ============================================================================
# 3. 三维旋转小工具（只依赖 numpy）
# ============================================================================

def skew(w: np.ndarray) -> np.ndarray:
    """向量 w 的反对称矩阵 [w]_x，满足 [w]_x * v = w × v。"""
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]], dtype=np.float64)


def rodrigues(w: np.ndarray) -> np.ndarray:
    """Rodrigues 公式：旋转向量 w -> 3x3 旋转矩阵 exp([w]_x)。"""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-12:
        # 小角度一阶近似，避免除以 0
        return np.eye(3) + K
    K = K / theta
    return (np.eye(3)
            + math.sin(theta) * K
            + (1.0 - math.cos(theta)) * (K @ K))


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """
    把近似旋转矩阵投影到 SO(3)：SVD 后取 U*V^T，并保证 det=+1。
    单应解出的 Rs 带噪声，不严格正交，LM 前后都要做这一步。
    """
    U, _, Vt = np.linalg.svd(R)
    R2 = U @ Vt
    if np.linalg.det(R2) < 0:
        U[:, -1] *= -1.0
        R2 = U @ Vt
    return R2


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度）。"""
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    return math.degrees(math.acos(c))


# ============================================================================
# 4. OpenCV 圆点检测
# ============================================================================

def _estimate_pitch_px(pts: np.ndarray) -> float:
    """用最近邻距离中位数估计点距（像素），供三角形搜索窗口使用。"""
    if len(pts) < 2:
        return 1.0
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.median(np.min(d, axis=1)))


def _contour_dots(contours, min_area: float, max_area: float,
                  min_circ: float, min_axis_ratio: float = 0.55):
    """
    从二值图轮廓中筛出"圆形圆点"候选。

    过滤条件：
      * 面积在合理范围；
      * 圆度 4*pi*A/P^2 足够大；
      * 椭圆拟合的长短轴比接近 1；
      * approxPolyDP 后顶点数 > 3（排除三角形标记）。
    返回 (中心点, 面积, 圆度)，中心点来自 fitEllipse，已经是亚像素级。
    """
    pts, areas, circs = [], [], []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        per = float(cv2.arcLength(c, True))
        if per <= 1e-6:
            continue
        circ = 4.0 * math.pi * area / (per * per)
        if circ < min_circ:
            continue
        if len(c) < 5:
            continue
        try:
            (cx, cy), (d1, d2), _ = cv2.fitEllipse(c)
        except cv2.error:
            continue
        major = max(d1, d2)
        minor = min(d1, d2)
        if major <= 0 or minor / major < min_axis_ratio:
            continue
        approx = cv2.approxPolyDP(c, 0.03 * per, True)
        if len(approx) <= 3:
            # 三角形标记是 3 个顶点；圆点不应该被 approxPolyDP 压成 3 个
            continue
        pts.append([cx, cy])
        areas.append(area)
        circs.append(circ)
    return (np.asarray(pts, dtype=np.float64),
            np.asarray(areas, dtype=np.float64),
            np.asarray(circs, dtype=np.float64))


def _choose_n_points(pts: np.ndarray, areas: np.ndarray, circs: np.ndarray,
                     n: int) -> Optional[np.ndarray]:
    """
    候选点多于 n 时，选出最像规则点阵的 n 个。

    做法：
      1) 用"每个点在 0.6~1.4 倍点距内至少有几个邻居"筛掉孤立噪声；
         7x7 网格的角点有 2 个邻居，边点 3 个，内部 4 个。
      2) 在剩下的点里按"圆度高 + 面积接近中位数"排序，取前 n 个。
    """
    if len(pts) == n:
        return pts
    if len(pts) < n:
        return None

    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = np.min(d, axis=1)
    pitch_est = float(np.median(nn))

    if pitch_est > 1e-9:
        neighbor_cnt = ((d > 0.6 * pitch_est) & (d < 1.4 * pitch_est)).sum(axis=1)
        keep = neighbor_cnt >= 2
        idx = np.where(keep)[0] if keep.sum() >= n else np.arange(len(pts))
    else:
        idx = np.arange(len(pts))

    med_area = float(np.median(areas[idx]))
    # 圆度为主，面积偏离中位数为辅
    score = (circs[idx]
             - 0.15 * np.abs(np.log(np.maximum(areas[idx], 1e-12)
                                    / max(med_area, 1e-12))))
    order = idx[np.argsort(score)[::-1]]
    return pts[order[:n]]


def _quad_area(q: np.ndarray) -> float:
    """四边形面积（顶点按环序给出，用鞋带公式）。"""
    x = q[:, 0]
    y = q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                          - np.dot(y, np.roll(x, -1))))


def _min_pair_dist(q: np.ndarray) -> float:
    """四个点中最近两点之间的距离，用来在面积相近的四边形里优先选真角点。"""
    return min(float(np.linalg.norm(q[i] - q[j]))
               for i in range(4) for j in range(i + 1, 4))


def _same_quad(a: np.ndarray, b: np.ndarray, tol: float = 0.5) -> bool:
    """两组四点是否表示同一组点（与顺序无关）。"""
    if a.shape != b.shape:
        return False
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return bool(np.all(d.min(axis=1) < tol) and np.all(d.min(axis=0) < tol))


def _corner_candidates(pts: np.ndarray) -> list[np.ndarray]:
    """
    给出若干组"4 个网格角点"候选。

    为什么不能只用 minAreaRect：
      当标定板相对相机倾斜时，正交投影下的 7x7 点阵在图像里是一个
      平行四边形（有剪切），它的最小外接矩形角点会跑出点阵边界，
      "最近圆点"可能匹配到错误的一行/一列。因此首选：

      (a) 凸包 + 最大面积四边形
          49 个点的凸包顶点就是点阵边界；面积最大的四边形一定由 4 个
          角点组成（把角点沿边移动会减小面积）。噪声导致面积几乎相同时，
          再用"最近两点距离最大"挑出真正的角点。

      (b) minAreaRect + 最近圆点
          作为备选，在点阵接近正交、无剪切时很好用。
    """
    pts32 = np.asarray(pts, dtype=np.float32)
    cands: list[np.ndarray] = []

    # ---------- (a) 凸包最大面积四边形 ----------
    try:
        hull = cv2.convexHull(pts32).reshape(-1, 2).astype(np.float64)
    except cv2.error:
        hull = np.empty((0, 2), dtype=np.float64)

    if 4 <= len(hull) <= 24:
        quads = []
        for comb in itertools.combinations(range(len(hull)), 4):
            q = hull[list(comb)]
            a = _quad_area(q)
            if a > 0:
                quads.append((a, q))
        if quads:
            amax = max(a for a, _ in quads)
            # 面积与最大值相差 1% 以内的都保留（噪声/共线点会让面积略有差异）
            near = [q for a, q in quads if a >= amax * (1.0 - 1e-2)]
            near.sort(key=_min_pair_dist, reverse=True)
            cands.append(near[0])
            cands.append(max(quads, key=lambda t: t[0])[1])

    # ---------- (b) minAreaRect 四角 -> 最近实测点 ----------
    try:
        box = cv2.boxPoints(cv2.minAreaRect(pts32))
        q = []
        used = []
        for b in box:
            d = np.linalg.norm(pts32 - b, axis=1)
            k = int(np.argmin(d))
            if k in used:       # 同一个圆点被选了两次，说明这个候选退化
                q = []
                break
            used.append(k)
            q.append(pts32[k])
        if len(q) == 4:
            cands.append(np.asarray(q, dtype=np.float64))
    except cv2.error:
        pass

    # ---------- 去重 ----------
    out: list[np.ndarray] = []
    for q in cands:
        if not any(_same_quad(q, r) for r in out):
            out.append(q)
    return out


def _corner_grid_rms(pts: np.ndarray, corners: np.ndarray,
                     board: BoardSpec) -> float:
    """
    给定一组四角，尝试 8 种"理想角点 -> 图像四角"的对应关系
    （4 个循环移位 × 顺/逆时针），用四角单应预测全部 49 点，
    返回与最近实测点的最小 RMS。RMS 越小说明这组四角越可信。
    """
    if len(corners) != 4 or len(pts) != board.n_points:
        return float("inf")

    cw = _order_cw(corners)
    xmax = (board.nx - 1) * board.pitch_mm
    ymax = (board.ny - 1) * board.pitch_mm
    ideal = np.float32([[0, 0], [xmax, 0], [xmax, ymax], [0, ymax]])
    grid = board.object_points().reshape(-1, 1, 2).astype(np.float32)

    best = float("inf")
    for shift in range(4):
        base = np.roll(cw, shift, axis=0)
        for dst in (base, base[::-1]):
            try:
                H = cv2.getPerspectiveTransform(
                    ideal, np.asarray(dst, dtype=np.float32))
            except cv2.error:
                continue
            pred = cv2.perspectiveTransform(grid, H).reshape(-1, 2)
            matched = _match_nearest(pred, pts)
            rms = float(np.sqrt(np.mean(
                np.sum((pred - matched) ** 2, axis=1))))
            best = min(best, rms)
    return best


def _find_grid_corners(pts: np.ndarray,
                       board: Optional[BoardSpec] = None) -> Optional[np.ndarray]:
    """
    找点阵的 4 个角点。

    board 给出时，用整片点阵的网格 RMS 在候选里挑最好的；
    不给时返回第一个候选（凸包最大面积四边形），只用于粗略定位。
    """
    cands = _corner_candidates(pts)
    if not cands:
        return None
    if board is None:
        return cands[0]
    return min(cands, key=lambda q: _corner_grid_rms(pts, q, board))


def _order_cw(corners: np.ndarray) -> np.ndarray:
    """
    把 4 个角点按"图像上看到的顺时针"排序。

    图像坐标 v 向下，所以 atan2(dy,dx) 递增方向就是视觉顺时针：
    左上 -> 右上 -> 右下 -> 左下。
    """
    c = corners.mean(axis=0)
    ang = np.arctan2(corners[:, 1] - c[1], corners[:, 0] - c[0])
    return corners[np.argsort(ang)]


def _match_nearest(pred: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """
    把预测的 49 个点逐一匹配到最近的实测点（贪心、不重复）。

    因为 pred 是由 4 个角点单应预测出来的，误差通常 < 1 px，而点距
    有几十 px，所以最近邻是安全的。
    """
    n = len(pred)
    used = np.zeros(len(measured), dtype=bool)
    out = np.zeros((n, 2), dtype=np.float64)
    for j in range(n):
        d = np.linalg.norm(measured - pred[j], axis=1)
        d[used] = np.inf
        k = int(np.argmin(d))
        used[k] = True
        out[j] = measured[k]
    return out


def _grid_score(pts: np.ndarray, board: BoardSpec) -> float:
    """
    给一组 n 个点打"规则 7x7 网格"分数：对每组四角候选、每种角点对应
    关系都做一次四角单应预测，返回最小 RMS。分数越小越像标准点阵。
    """
    if len(pts) != board.n_points:
        return float("inf")
    best = float("inf")
    for corners in _corner_candidates(pts):
        best = min(best, _corner_grid_rms(pts, corners, board))
    return best


def _dots_are_dark(gray: np.ndarray, pts: np.ndarray,
                   pitch_px: float) -> bool:
    """
    判断检测到的圆点在图像里是"暗点"还是"亮点"。

    不能直接用二值化的极性：当背景是大片白色时，用 THRESH_BINARY 找到的
    圆点轮廓其实是白色区域里的"洞"（hole），极性标为 bright，但圆点本身
    仍是暗的。灰度质心修正必须知道圆点真实的明暗，否则会把中心推反。
    这里直接比较圆心小窗口与周围圆环的平均灰度。
    """
    h, w = gray.shape
    r_ring = 0.60 * pitch_px
    inner, outer = [], []
    for u, v in pts[:12]:
        xi, yi = int(round(u)), int(round(v))
        if 2 <= xi < w - 2 and 2 <= yi < h - 2:
            inner.append(float(gray[yi - 2:yi + 3, xi - 2:xi + 3].mean()))
        for a in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            x = int(round(u + r_ring * math.cos(a)))
            y = int(round(v + r_ring * math.sin(a)))
            if 0 <= x < w and 0 <= y < h:
                outer.append(float(gray[y, x]))
    if not inner or not outer:
        return True
    return float(np.mean(inner)) < float(np.mean(outer))


def _refine_centers(gray: np.ndarray, pts: np.ndarray,
                    dark_dots: bool, radius: float) -> np.ndarray:
    """
    椭圆中心已经不错；再用局部灰度质心做一次亚像素修正。

    dark_dots=True  ：黑点，权值 = 窗口最大灰度 - 像素灰度
    dark_dots=False ：亮点，权值 = 像素灰度 - 窗口最小灰度
    修正量超过 2 px 时认为是质心被旁边结构拉走，保留椭圆中心。
    """
    h, w = gray.shape
    r = max(3, int(round(radius)))
    out = []
    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - r), min(w, xi + r + 1)
        y0, y1 = max(0, yi - r), min(h, yi + r + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            out.append([x, y])
            continue
        patch = gray[y0:y1, x0:x1].astype(np.float64)
        if dark_dots:
            wgt = np.clip(patch.max() - patch, 0.0, None)
        else:
            wgt = np.clip(patch - patch.min(), 0.0, None)
        s = float(wgt.sum())
        if s < 1e-9:
            out.append([x, y])
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = float((wgt * xx).sum() / s)
        ny = float((wgt * yy).sum() / s)
        if math.hypot(nx - x, ny - y) <= 2.0:
            out.append([nx, ny])
        else:
            out.append([x, y])
    return np.asarray(out, dtype=np.float64)


def detect_dots(gray: np.ndarray, board: BoardSpec, opts: CalibOptions):
    """
    在灰度图里检测圆点中心。

    做法是"参数扫描 + 网格规则性打分"：
      * 两种极性（黑点/白点）分别做 Otsu 二值化；
      * 对每个二值图用多档圆度阈值提取圆点；
      * 候选点多于 49 时用邻域密度 + 圆度选 49 个；
      * 用 7x7 网格四角单应的 RMS 给每组候选打分，取代价最小的一组；
      * 最后用灰度质心做亚像素修正。

    返回：
      centers, binary, info, score
    其中 binary 是最终采用的二值图，后面找三角形标记还要用。
    """
    h, w = gray.shape
    n = board.n_points

    # 自动面积范围：按图像短边的比例给一个很宽的窗口
    min_area = (opts.dot_min_area if opts.dot_min_area is not None
                else max(8.0, (min(h, w) / 80.0) ** 2))
    max_area = (opts.dot_max_area if opts.dot_max_area is not None
                else (min(h, w) / 10.0) ** 2)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    best = None  # (score, pts, binary, info, polarity)

    for polarity, mode in (("dark", cv2.THRESH_BINARY_INV),
                           ("bright", cv2.THRESH_BINARY)):
        _, binary = cv2.threshold(
            blurred, 0, 255, mode | cv2.THRESH_OTSU)
        # 闭运算把圆点边缘的小缺口补上，避免圆度被拉低
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        for cmin in (0.55, 0.65, 0.75, 0.85):
            pts, areas, circs = _contour_dots(
                contours, min_area, max_area, cmin,
                opts.dot_min_axis_ratio)
            if len(pts) < n:
                continue
            sel = _choose_n_points(pts, areas, circs, n)
            if sel is None or len(sel) != n:
                continue
            score = _grid_score(sel, board)
            info = (f"polarity={polarity}, circ>={cmin:.2f}, "
                    f"候选={len(pts)}, 网格RMS={score:.3f}px")
            if best is None or score < best[0]:
                best = (score, sel, binary, info, polarity)
            # 已经非常像标准网格，提前结束参数扫描
            if score < 0.5:
                break
        if best is not None and best[0] < 0.5:
            break

    if best is None:
        raise RuntimeError(
            "未找到足够的圆点轮廓。请检查：\n"
            "  * 图像是否过曝/欠曝；\n"
            "  * 圆点是否被边框或反光干扰；\n"
            "  * 必要时手动调 dot_min_area / dot_max_area / "
            "dot_min_circularity / dot_min_axis_ratio。")

    score, pts, binary, info, polarity = best
    pitch_px = _estimate_pitch_px(pts)
    # 明暗由灰度直接判断，不能沿用二值化极性（见 _dots_are_dark 的说明）
    dark_dots = _dots_are_dark(gray, pts, pitch_px)
    pts = _refine_centers(gray, pts, dark_dots=dark_dots,
                          radius=0.35 * pitch_px)
    return pts, binary, info, score


def find_triangle(binary: np.ndarray, corners: np.ndarray,
                  pitch_px: float):
    """
    找标定板方框角上的三角形标记。

    首选：在二值图中找"3 个顶点、实心、靠近某个网格角点"的轮廓；
    退化：比较 4 个网格角点外侧小窗口的前景像素比例，最高的那个当作
          三角形所在角（方框在四角都有边，但三角形会额外多一块实心区域）。

    返回 (三角形质心或 None, 方法名)。质心只用来判断"哪个角是原点"，
    不需要很精确。
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    best = None
    for c in contours:
        area = float(cv2.contourArea(c))
        # 三角形面积大致在 0.02~8 个点距平方之间
        if area < max(20.0, 0.02 * pitch_px * pitch_px):
            continue
        if area > 8.0 * pitch_px * pitch_px:
            continue
        per = float(cv2.arcLength(c, True))
        if per <= 1e-6:
            continue
        approx = cv2.approxPolyDP(c, 0.04 * per, True)
        if len(approx) != 3:
            continue
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1e-9:
            continue
        solidity = area / hull_area
        if solidity < 0.85:
            continue
        cen = approx.reshape(-1, 2).astype(np.float64).mean(axis=0)
        dist = float(np.min(np.linalg.norm(corners - cen, axis=1)))
        if dist > 3.0 * pitch_px:
            continue
        score = solidity * 10.0 - dist / max(pitch_px, 1e-9)
        if best is None or score > best[0]:
            best = (score, cen, "contour")

    if best is not None:
        return best[1], best[2]

    # ---- 退化方案：角点外侧窗口的暗像素比例 ----
    center = corners.mean(axis=0)
    fracs = []
    for cor in corners:
        d = cor - center
        nd = float(np.linalg.norm(d))
        if nd < 1e-9:
            fracs.append(0.0)
            continue
        d = d / nd
        sample = cor + 0.8 * pitch_px * d
        half = max(3, int(round(0.5 * pitch_px)))
        x0 = max(0, int(round(sample[0])) - half)
        x1 = min(binary.shape[1], int(round(sample[0])) + half + 1)
        y0 = max(0, int(round(sample[1])) - half)
        y1 = min(binary.shape[0], int(round(sample[1])) + half + 1)
        if x1 <= x0 or y1 <= y0:
            fracs.append(0.0)
            continue
        fracs.append(float(np.mean(binary[y0:y1, x0:x1] > 0)))
    fracs = np.asarray(fracs, dtype=np.float64)
    k = int(np.argmax(fracs))
    others = np.delete(fracs, k)
    if len(others) and (fracs[k] - np.median(others)) > 0.04:
        return corners[k] + 1e-6, "corner-darkness"

    return None, "not-found"


def order_board_points(centers: np.ndarray, board: BoardSpec,
                       triangle_centroid: Optional[np.ndarray] = None,
                       override=None):
    """
    把检测到的 49 个无次序圆点排成与 BoardSpec.object_points() 一致的顺序。

    关键步骤
    --------
    1) 找 4 个角上的圆点，按图像顺时针排成 cw[0..3]；
    2) 三角形所在角 cw[k] 定为板坐标原点 (0,0)；
    3) 从原点出发：
          +X = 顺时针序列的"逆时针下一点" cw[k-1]
          +Y = 顺时针序列的"顺时针下一点" cw[k+1]
       这个约定使板坐标系的 Z 轴指向观察者（X×Y 朝外），与论文/硕士论文
       中 r33<0 的约定一致，并且对 c2/c3 是同一套物理方向；
    4) 用 4 个角点求单应，把 49 个理想板坐标投影到图像，逐个匹配最近实测点；
    5) 排序 RMS 用来判断这一步是否可靠。

    override 可传：
      * int 0..3：直接指定 cw 中的三角形角序号；
      * "TL"/"TR"/"BR"/"BL"：按图像象限人工指定；
      * None：使用 triangle_centroid。
    """
    n = board.n_points
    if len(centers) != n:
        raise ValueError(f"检测到 {len(centers)} 个点，期望 {n} 个")

    cands = _corner_candidates(centers)
    if not cands:
        raise ValueError("无法从点云中确定 4 个网格角点")

    xmax = (board.nx - 1) * board.pitch_mm
    ymax = (board.ny - 1) * board.pitch_mm
    # 理想四角顺序：(0,0), (+X,0), (0,+Y), (+X,+Y)
    ideal = np.float32([[0, 0], [xmax, 0], [0, ymax], [xmax, ymax]])
    grid = board.object_points()
    last_reason = "四角单应求解失败"

    best = None  # (rms, ordered, k, cw)
    for corners in cands:
        cw = _order_cw(corners)
        k = None

        # ---- (i) 人工覆盖优先 ----
        if isinstance(override, (int, np.integer)):
            k = int(override) % 4
        elif isinstance(override, str):
            label = override.upper()
            s = cw[:, 0] + cw[:, 1]
            d = cw[:, 0] - cw[:, 1]
            if label == "TL":
                target = cw[int(np.argmin(s))]
            elif label == "TR":
                target = cw[int(np.argmax(d))]
            elif label == "BR":
                target = cw[int(np.argmax(s))]
            elif label == "BL":
                target = cw[int(np.argmin(d))]
            else:
                target = None
            if target is not None:
                k = int(np.argmin(np.linalg.norm(cw - target, axis=1)))

        # ---- (ii) 否则用三角形质心最近的角点作为原点 ----
        if k is None:
            if triangle_centroid is None:
                last_reason = "未检测到三角形标记，且没有提供 order override"
                continue
            k = int(np.argmin(np.linalg.norm(cw - triangle_centroid, axis=1)))

        # 原点 O、+X 角、+Y 角、对角角
        O = cw[k]
        Xc = cw[(k - 1) % 4]
        Yc = cw[(k + 1) % 4]
        Opp = cw[(k + 2) % 4]

        try:
            H = cv2.getPerspectiveTransform(
                ideal, np.asarray([O, Xc, Yc, Opp], dtype=np.float32))
        except cv2.error:
            continue

        pred = cv2.perspectiveTransform(
            grid.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
        ordered = _match_nearest(pred, centers)
        rms = float(np.sqrt(np.mean(np.sum((pred - ordered) ** 2, axis=1))))

        if best is None or rms < best[0]:
            best = (rms, ordered, k, cw)

    if best is None:
        raise ValueError(last_reason)

    return best[1], grid, best[0], best[2], best[3]


# ============================================================================
# 5. 单应、内参、外参
# ============================================================================

def fit_homography(obj_xy: np.ndarray, img_uv: np.ndarray):
    """
    远心相机的仿射 DLT。

    因为正交投影 + 平面板，H 必须是
        H = [[h11,h12,h13],
             [h21,h22,h23],
             [0,  0,  1 ]]
    所以模型是
        u = h11*X + h12*Y + h13
        v = h21*X + h22*Y + h23
    只有 6 个未知数，不需要针孔相机的齐次尺度因子。

    数值上先减去质心再解 4 个斜率，最后补回截距，条件数更好。
    返回 (H, RMS)。
    """
    obj_xy = np.asarray(obj_xy, dtype=np.float64)
    img_uv = np.asarray(img_uv, dtype=np.float64)
    X, Y = obj_xy[:, 0], obj_xy[:, 1]
    u, v = img_uv[:, 0], img_uv[:, 1]

    Xm, Ym = float(X.mean()), float(Y.mean())
    um, vm = float(u.mean()), float(v.mean())
    dX, dY = X - Xm, Y - Ym
    du, dv = u - um, v - vm

    A = np.zeros((2 * len(X), 4), dtype=np.float64)
    b = np.zeros(2 * len(X), dtype=np.float64)
    A[0::2, 0] = dX
    A[0::2, 1] = dY
    b[0::2] = du
    A[1::2, 2] = dX
    A[1::2, 3] = dY
    b[1::2] = dv

    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    a, b_, c, d = [float(x) for x in sol]

    h13 = um - a * Xm - b_ * Ym
    h23 = vm - c * Xm - d * Ym
    H = np.array([[a, b_, h13],
                  [c, d, h23],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

    pred = np.column_stack([a * X + b_ * Y + h13,
                            c * X + d * Y + h23])
    rms = float(np.sqrt(np.mean(np.sum((pred - img_uv) ** 2, axis=1))))
    return H, rms


def _orthogonality_residual(p: np.ndarray,
                            Hs: Sequence[np.ndarray]) -> np.ndarray:
    """内参回退优化用的残差：每张图 Rs^T Rs - I 的三个独立元素。"""
    A = np.array([[p[0], p[2], 0.0],
                  [0.0, p[1], 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    Ainv = np.linalg.inv(A)
    out = []
    for H in Hs:
        Rs = (Ainv @ H)[:2, :2]
        M = Rs.T @ Rs - np.eye(2)
        out.extend([M[0, 0], M[1, 1], M[0, 1]])
    return np.asarray(out, dtype=np.float64)


def _solve_intrinsics_gn(Hs: Sequence[np.ndarray],
                         p0: Sequence[float]):
    """
    线性解失败时的回退：直接最小化多图的正交性残差 ||Rs^T Rs - I||^2。
    只有 3 个未知数 (alpha,beta,gamma)，用数值 Jacobian + LM 足够。
    """
    p = np.asarray(p0, dtype=np.float64).copy()
    if p[0] <= 0:
        p[0] = 500.0
    if p[1] <= 0:
        p[1] = 500.0

    lam = 1e-3
    r = _orthogonality_residual(p, Hs)
    cost = float(r @ r)

    for _ in range(80):
        J = np.zeros((len(r), 3), dtype=np.float64)
        for j in range(3):
            h = 1e-6 * max(1.0, abs(p[j]))
            pp = p.copy()
            pp[j] += h
            J[:, j] = (_orthogonality_residual(pp, Hs) - r) / h

        D = np.linalg.norm(J, axis=0)
        D[D < 1e-12] = 1.0
        Js = J / D
        Hn = Js.T @ Js
        g = Js.T @ r

        accepted = False
        for _ in range(8):
            try:
                step_s = np.linalg.solve(Hn + lam * np.eye(3), -g)
            except np.linalg.LinAlgError:
                step_s = np.linalg.lstsq(Hn + lam * np.eye(3), -g,
                                         rcond=None)[0]
            dp = step_s / D
            cand = p + dp
            if cand[0] <= 1e-6 or cand[1] <= 1e-6:
                lam *= 10.0
                continue
            rc = _orthogonality_residual(cand, Hs)
            cc = float(rc @ rc)
            if cc < cost:
                p, r, cost = cand, rc, cc
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                break
            lam *= 10.0
            if lam > 1e12:
                break
        if not accepted:
            break

    return p


def solve_intrinsics(Hs: Sequence[np.ndarray]):
    """
    多图线性求解内参 A（论文 Eq.(14)-(17)）。

    对每张图的 H：
        x = h21^2 + h22^2
        y = h11*h21 + h12*h22
        z = h11^2 + h12^2
        w = (h11*h22 - h12*h21)^2
    由 det(Rs^T Rs - I)=0 展开得到
        l1 - l2*x - l3*z + 2*l4*y = -w
    其中
        l1 = alpha^2*beta^2
        l2 = alpha^2 + gamma^2
        l3 = beta^2
        l4 = beta*gamma
    堆叠 n 张图后最小二乘求 L，再回代：
        beta  = sqrt(l3)
        alpha = sqrt((l2*l3 - l4^2)/l3)
        gamma = l4/beta

    注意：列量级差别很大（l1~1e10, l3~1e5），所以先做列归一化再解。
    返回 (A, L, G 的条件数, 线性残差)。
    """
    G, rhs = [], []
    for H in Hs:
        h11, h12, _ = H[0]
        h21, h22, _ = H[1]
        x = h21 * h21 + h22 * h22
        y = h11 * h21 + h12 * h22
        z = h11 * h11 + h12 * h12
        det = h11 * h22 - h12 * h21
        G.append([1.0, -x, -z, 2.0 * y])
        rhs.append(-det * det)

    G = np.asarray(G, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)

    # 列归一化，改善条件数
    col = np.linalg.norm(G, axis=0)
    col[col < 1e-12] = 1.0
    Gs = G / col
    Ls, *_ = np.linalg.lstsq(Gs, rhs, rcond=None)
    L = Ls / col
    cond = float(np.linalg.cond(Gs))

    l1, l2, l3, l4 = [float(x) for x in L]
    residual = G @ L - rhs

    if l3 <= 0 or (l2 * l3 - l4 * l4) <= 0:
        # 线性解数值失效，回退到直接优化正交性残差
        log("  [警告] 线性内参解出现非正数，改用正交性残差回退优化。")
        p = _solve_intrinsics_gn(Hs, [max(l2, 1.0), math.sqrt(max(l3, 1.0)), 0.0])
        l2, l3, l4 = p[0] ** 2 + p[2] ** 2, p[1] ** 2, p[1] * p[2]
        l1 = (p[0] * p[1]) ** 2

    beta = math.sqrt(max(l3, 1e-12))
    alpha = math.sqrt(max((l2 * l3 - l4 * l4) / l3, 1e-12))
    gamma = l4 / beta

    A = np.array([[alpha, gamma, 0.0],
                  [0.0, beta, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return A, np.array([l1, l2, l3, l4]), cond, residual


def extrinsics_from_H(H: np.ndarray, A: np.ndarray):
    """
    Ks = A^{-1} H（论文 Eq.(18)）。
    Ks 的左上 2x2 是 R 的前两列；第三列是 (tx,ty,1)。
    返回 (Rs 2x2, t=(tx,ty))。
    """
    Ks = np.linalg.inv(A) @ H
    Rs = Ks[:2, :2].copy()
    t = Ks[:2, 2].copy()
    return Rs, t


def _base_third_components(Rs: np.ndarray):
    """
    由 Rs 的正交性给出 |r13|、|r23| 以及它们相对符号的"基准组合"。

    旋转矩阵第一、二行正交：
        r11*r21 + r12*r22 + r13*r23 = 0
    所以 r13*r23 = -(r11*r21 + r12*r22)。
    由此可确定 r13 与 r23 是同号还是异号；再乘一个全局 sigma=±1
    就是两个候选解。sigma 由 s1/s2 图像对的 Z 位移确定。
    """
    r11, r12 = float(Rs[0, 0]), float(Rs[0, 1])
    r21, r22 = float(Rs[1, 0]), float(Rs[1, 1])

    m13 = math.sqrt(max(0.0, 1.0 - r11 * r11 - r12 * r12))
    m23 = math.sqrt(max(0.0, 1.0 - r21 * r21 - r22 * r22))
    prod = -(r11 * r21 + r12 * r22)

    # 若 prod>=0，r13、r23 同号；否则异号
    b23 = m23 if prod >= 0 else -m23
    return m13, b23


def build_R(Rs: np.ndarray, r13: float, r23: float) -> np.ndarray:
    """由 Rs、r13、r23 及 r3 = r1 × r2 补全旋转矩阵，再投影到 SO(3)。"""
    r1 = np.array([Rs[0, 0], Rs[0, 1], r13], dtype=np.float64)
    r2 = np.array([Rs[1, 0], Rs[1, 1], r23], dtype=np.float64)
    r3 = np.cross(r1, r2)
    R = np.vstack([r1, r2, r3])
    return orthonormalize(R)


def choose_sigma_for_view(Rs: np.ndarray, n_ref: np.ndarray) -> float:
    """
    非参考图的 r13/r23 符号：在 ±两个候选里，选第三列与参考位姿
    第三列点积更大的那个。平面 Z=0 的投影对第三列不敏感，所以这个选择
    只影响外参 R 的物理解释，不影响重投影误差。
    """
    b13, b23 = _base_third_components(Rs)
    r33 = float(Rs[0, 0] * Rs[1, 1] - Rs[0, 1] * Rs[1, 0])
    n1 = np.array([b13, b23, r33], dtype=np.float64)
    n2 = np.array([-b13, -b23, r33], dtype=np.float64)
    return 1.0 if float(n1 @ n_ref) >= float(n2 @ n_ref) else -1.0


def disambiguate_signs(A: np.ndarray, Rs1: np.ndarray,
                       duv: np.ndarray, zd: float):
    """
    用 s1/s2 图像对消歧 r13/r23 符号（论文 Eq.(25)）。

    设标定板从 s1 位姿沿板 Z 轴平移 zd。对任意板点 (Xw,Yw)：
        u2 - u1 = (alpha*r13 + gamma*r23) * zd
        v2 - v1 =  beta*r23 * zd
    所以
        r23_meas = dv / (beta*zd)
        r13_meas = du/(alpha*zd) - (gamma/alpha)*r23_meas

    用 49 个点的位移中位数，抗个别点匹配错误。
    返回 (sigma, r13_meas, r23_meas, base13, base23, quality)。
    quality 是实测幅值与正交性幅值的相对偏差，>0.3 说明图像对可能不可靠。
    """
    if abs(zd) < 1e-12:
        raise ValueError("Z 位移 z_shift_mm 不能为 0")

    alpha = float(A[0, 0])
    beta = float(A[1, 1])
    gamma = float(A[0, 1])

    du = float(np.median(duv[:, 0]))
    dv = float(np.median(duv[:, 1]))

    r23_meas = dv / (beta * zd)
    r13_meas = du / (alpha * zd) - (gamma / alpha) * r23_meas

    b13, b23 = _base_third_components(Rs1)
    score = r13_meas * b13 + r23_meas * b23
    sigma = 1.0 if score >= 0 else -1.0

    e13 = abs(abs(r13_meas) - abs(b13)) / max(abs(b13), 1e-9)
    e23 = abs(abs(r23_meas) - abs(b23)) / max(abs(b23), 1e-9)
    quality = max(e13, e23)
    if abs(score) < 1e-12:
        quality = 1.0

    return sigma, r13_meas, r23_meas, b13, b23, quality


# ============================================================================
# 6. 非线性优化：自实现 LM（numpy）
# ============================================================================

def _view_quantities(state: LMState, R: np.ndarray, t: np.ndarray,
                     obj: np.ndarray, u0: float, v0: float):
    """
    单个视图的投影中间量。

    注意旋转扰动用的是 q = R*[X,Y,0]^T（不含平移 t），
    因为左扰动 R <- exp(dw)R 只旋转"板->相机"的向量，不旋转平移。
    """
    X, Y = obj[:, 0], obj[:, 1]

    qx = R[0, 0] * X + R[0, 1] * Y
    qy = R[1, 0] * X + R[1, 1] * Y
    qz = R[2, 0] * X + R[2, 1] * Y

    Xc = qx + t[0]
    Yc = qy + t[1]

    x = state.alpha * Xc + state.gamma * Yc
    y = state.beta * Yc

    r2 = x * x + y * y
    s = state.k1 + 2.0 * state.k2 * r2
    rad = 1.0 + state.k1 * r2 + state.k2 * r2 * r2

    u = u0 + x * rad
    v = v0 + y * rad

    return dict(Xc=Xc, Yc=Yc, qx=qx, qy=qy, qz=qz,
                x=x, y=y, r2=r2, s=s, rad=rad, u=u, v=v)


def _residuals(state: LMState, obj: np.ndarray,
               imgs: Sequence[np.ndarray], u0: float, v0: float):
    """所有图、所有点的像素残差，按 [u0,v0,u1,v1,...] 展平。"""
    parts = []
    for R, t, uv in zip(state.Rs, state.ts, imgs):
        q = _view_quantities(state, R, t, obj, u0, v0)
        parts.append(np.column_stack(
            [q["u"] - uv[:, 0], q["v"] - uv[:, 1]]).ravel())
    return np.concatenate(parts)


def _jacobian(state: LMState, obj: np.ndarray,
              imgs: Sequence[np.ndarray], u0: float, v0: float):
    """
    解析 Jacobian。

    参数顺序：
        [alpha, beta, gamma, k1, k2,
         (wx,wy,wz, tx,ty)_图0, (wx,wy,wz, tx,ty)_图1, ...]

    旋转采用左扰动 R <- exp(dw) R：
        dXc/dw = [0, qz, -qy]
        dYc/dw = [-qz, 0, qx]

    畸变：
        rad = 1 + k1*r2 + k2*r2^2
        du/dx = rad + 2*x^2*(k1+2*k2*r2)
        du/dy = 2*x*y*(k1+2*k2*r2)
        dv/dx = 2*x*y*(k1+2*k2*r2)
        dv/dy = rad + 2*y^2*(k1+2*k2*r2)
    """
    m = len(obj)
    n = len(imgs)
    npar = 5 + 5 * n
    J = np.zeros((2 * n * m, npar), dtype=np.float64)
    r = np.zeros(2 * n * m, dtype=np.float64)

    alpha, beta, gamma = state.alpha, state.beta, state.gamma
    k1, k2 = state.k1, state.k2

    for i, (R, t, uv) in enumerate(zip(state.Rs, state.ts, imgs)):
        q = _view_quantities(state, R, t, obj, u0, v0)

        Xc, Yc = q["Xc"], q["Yc"]
        qx, qy, qz = q["qx"], q["qy"], q["qz"]
        x, y, r2, s, rad = q["x"], q["y"], q["r2"], q["s"], q["rad"]

        # 对 x,y 的导数（畸变链式）
        du_dx = rad + 2.0 * x * x * s
        du_dy = 2.0 * x * y * s
        dv_dx = du_dy
        dv_dy = rad + 2.0 * y * y * s

        rows_u = 2 * (i * m + np.arange(m))
        rows_v = rows_u + 1

        # ---- 内参 ----
        # alpha: dx/dalpha = Xc, dy/dalpha = 0
        J[rows_u, 0] = du_dx * Xc
        J[rows_v, 0] = dv_dx * Xc
        # beta: dx/dbeta = 0, dy/dbeta = Yc
        J[rows_u, 1] = du_dy * Yc
        J[rows_v, 1] = dv_dy * Yc
        # gamma: dx/dgamma = Yc, dy/dgamma = 0
        J[rows_u, 2] = du_dx * Yc
        J[rows_v, 2] = dv_dx * Yc
        # k1, k2
        J[rows_u, 3] = x * r2
        J[rows_v, 3] = y * r2
        J[rows_u, 4] = x * r2 * r2
        J[rows_v, 4] = y * r2 * r2

        # ---- 每图旋转（左扰动）----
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

        # ---- 每图平移 ----
        # tx: dx/dtx = alpha, dy/dtx = 0
        J[rows_u, c0 + 3] = du_dx * alpha
        J[rows_v, c0 + 3] = dv_dx * alpha
        # ty: dx/dty = gamma, dy/dty = beta
        J[rows_u, c0 + 4] = du_dx * gamma + du_dy * beta
        J[rows_v, c0 + 4] = dv_dx * gamma + dv_dy * beta

        # ---- 残差 ----
        r[rows_u] = q["u"] - uv[:, 0]
        r[rows_v] = q["v"] - uv[:, 1]

    return J, r


def _huber_cost(r: np.ndarray, delta: float) -> float:
    """Huber 损失：小残差二次、大残差线性，抑制个别错点。"""
    rn = np.linalg.norm(r.reshape(-1, 2), axis=1)
    rho = np.where(rn <= delta,
                   0.5 * rn * rn,
                   delta * (rn - 0.5 * delta))
    return float(np.sum(rho))


def _copy_state(state: LMState) -> LMState:
    return LMState(state.alpha, state.beta, state.gamma,
                   state.k1, state.k2,
                   state.Rs.copy(), state.ts.copy())


def _apply_step(state: LMState, dp: np.ndarray) -> Optional[LMState]:
    """把参数增量作用到状态上；返回 None 表示该步不可接受。"""
    new = _copy_state(state)
    new.alpha += float(dp[0])
    new.beta += float(dp[1])
    new.gamma += float(dp[2])
    new.k1 += float(dp[3])
    new.k2 += float(dp[4])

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
              imgs: Sequence[np.ndarray], u0: float, v0: float,
              opts: CalibOptions):
    """
    Levenberg-Marquardt 联合优化。

    共享参数：alpha, beta, gamma, k1, k2
    每图参数：R（左扰动增量），tx, ty
    不优化 tz（远心正交投影下不可观测）。

    实现要点：
      * 列缩放 D = ||J[:,j]||，解决 alpha~500、k1~1e-9 量级悬殊的问题；
      * Huber 权 w = 1 (r<=delta) 或 delta/r，抑制错点；
      * 每轮先线性化一次，再试多个 lambda；接受后 lambda 减小，拒绝则增大。
    """
    n = len(imgs)
    npar = 5 + 5 * n
    delta = opts.huber_delta_px

    r = _residuals(state, obj, imgs, u0, v0)
    cost = _huber_cost(r, delta)
    lam = 1e-3

    if opts.lm_verbose:
        log(f"  [LM] 初始 Huber 代价 = {cost:.6f}")

    for it in range(opts.lm_max_iter):
        J, r = _jacobian(state, obj, imgs, u0, v0)

        # Huber 权重：每个点的 u/v 两个残差共用同一个权重
        rn = np.linalg.norm(r.reshape(-1, 2), axis=1)
        w = np.ones_like(rn)
        mask = rn > delta
        w[mask] = delta / rn[mask]
        sw = np.sqrt(np.repeat(w, 2))

        Jw = J * sw[:, None]
        rw = r * sw

        # 列缩放：让不同量纲的参数在同一个尺度上求解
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
            cand = _apply_step(state, dp)
            if cand is None:
                lam *= 10.0
                continue

            rc = _residuals(cand, obj, imgs, u0, v0)
            cc = _huber_cost(rc, delta)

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
            if opts.lm_verbose:
                log(f"  [LM] 第 {it:3d} 轮：无法再下降，停止。")
            break

        if opts.lm_verbose and (it % 10 == 0 or it == opts.lm_max_iter - 1):
            log(f"  [LM] 第 {it:3d} 轮：Huber 代价 = {cost:.6f}, "
                f"lambda = {lam:.2e}")

        if abs(old_cost - cost) < 1e-10 * max(1.0, old_cost):
            if opts.lm_verbose:
                log(f"  [LM] 第 {it:3d} 轮：代价变化 < 1e-10，收敛。")
            break

    return state, cost


def rebuild_Rs(state: LMState, ref_idx: int,
               sigma_ref: float) -> list[np.ndarray]:
    """
    LM 之后重建干净的 R 列表。

    平面 Z=0 的投影只直接使用 R 的前两列（第三列乘的是板坐标 Z=0）。
    第三列不进入残差，但它由前两列的正交性唯一确定（差一个符号），
    并不是可以独立优化的自由参数。这里用优化后的前两行 + 正交性重新
    补第三列，并按参考位姿的符号约定选 sigma，保证输出的 R 严格正交、
    符号一致。
    """
    Rs_raw_ref = state.Rs[ref_idx][:2, :2]
    b13, b23 = _base_third_components(Rs_raw_ref)
    R_ref = build_R(Rs_raw_ref, sigma_ref * b13, sigma_ref * b23)
    n_ref = R_ref[:, 2]

    out = []
    for i, R in enumerate(state.Rs):
        if i == ref_idx:
            out.append(R_ref)
            continue
        Rs_raw = R[:2, :2]
        b13, b23 = _base_third_components(Rs_raw)
        sig = choose_sigma_for_view(Rs_raw, n_ref)
        out.append(build_R(Rs_raw, sig * b13, sig * b23))
    return out


# ============================================================================
# 7. 标定主流程（真实数据和自检共用）
# ============================================================================

def _reprojection_stats(state: LMState, obj: np.ndarray,
                        imgs: Sequence[np.ndarray],
                        u0: float, v0: float):
    """最终重投影误差统计（不带 Huber 权重，真实像素误差）。"""
    r = _residuals(state, obj, imgs, u0, v0)
    n = len(imgs)
    m = len(obj)
    r3 = r.reshape(n, m, 2)
    eu = r3[:, :, 0]
    ev = r3[:, :, 1]
    err = np.linalg.norm(r3, axis=2)

    return dict(
        mean_u=float(eu.mean()),
        std_u=float(eu.std()),
        mean_v=float(ev.mean()),
        std_v=float(ev.std()),
        rms=float(np.sqrt(np.mean(err ** 2))),
        max_err=float(err.max()),
        per_image=[float(np.sqrt(np.mean(err[i] ** 2))) for i in range(n)],
    )


def solve_calibration(records: Sequence[ViewRecord],
                      pair_indices: Optional[tuple[int, int]],
                      opts: CalibOptions,
                      camera_name: str = "camera") -> CalibResult:
    """
    从一组 ViewRecord 出发执行完整求解链。

    这个函数是"真实数据标定"和"合成自检"共用的唯一入口，
    因此自检程序验证的就是真实程序所用的同一套算法。
    """
    n = len(records)
    if n < max(4, opts.min_images):
        raise ValueError(
            f"有效图像只有 {n} 张，至少需要 {max(4, opts.min_images)} 张。"
            "请增加绕三轴充分旋转的标定图，避免退化。")

    board = BoardSpec(opts.board_nx, opts.board_ny, opts.pitch_mm)

    # ---- 步骤 1：逐图仿射 DLT 求 H ----
    log("  [步骤 3/7] 逐图仿射 DLT 求单应 H ...")
    for rec in records:
        if rec.H is None:
            rec.H, rec.h_rms = fit_homography(rec.obj_xy, rec.img_uv)
        if not np.isfinite(rec.h_rms) or rec.h_rms > opts.homography_rms_max_px:
            raise ValueError(
                f"{rec.name}: 单应拟合 RMS={rec.h_rms:.3f}px 超过阈值 "
                f"{opts.homography_rms_max_px}px，可能有错点/错序。")
        log(f"    {rec.name:>20s}: H RMS = {rec.h_rms:.4f} px")

    Hs = [rec.H for rec in records]

    # ---- 步骤 2：多图线性求内参 A ----
    log("  [步骤 4/7] 由 det(Rs^T Rs - I)=0 堆叠多图，线性最小二乘求内参 A ...")
    A, L, cond, lin_res = solve_intrinsics(Hs)
    log(f"    alpha={A[0,0]:.4f} px/mm, beta={A[1,1]:.4f} px/mm, "
        f"gamma={A[0,1]:.4f} px/mm")
    log(f"    G 条件数 = {cond:.3e}, 线性方程残差 RMS = "
        f"{float(np.sqrt(np.mean(lin_res**2))):.3e}")
    if cond > 1e8:
        log("    [警告] G 条件数很大，说明标定板姿态变化不够；"
            "请多拍绕三轴旋转的图。")

    # ---- 步骤 3：Ks = A^{-1}H，取 Rs,t ----
    log("  [步骤 5/7] Ks = A^{-1}H，取每张图的前两列旋转和 (tx,ty) ...")
    for rec in records:
        rec.Rs, rec.t = extrinsics_from_H(rec.H, A)

    # 主点/畸变中心
    if opts.principal_point is not None:
        u0, v0 = [float(x) for x in opts.principal_point]
    else:
        w, h = records[0].image_size
        u0, v0 = w / 2.0, h / 2.0
        log(f"    主点/畸变中心未指定，取图像中心 (u0,v0)=({u0:.1f},{v0:.1f})")

    # ---- 步骤 4：s1/s2 图像对定 r13/r23 符号 ----
    log("  [步骤 6/7] 用 s1/s2 图像对 + 已知 Z 位移消歧 r13/r23 符号 ...")
    if pair_indices is None:
        ref_idx = 0
        sigma = 1.0
        r13_meas = r23_meas = float("nan")
        quality = float("nan")
        log("    [警告] 没有 s1/s2 图像对，r13/r23 符号无法消歧，"
            "按 sigma=+1 处理。请检查 pair 配置！")
    else:
        i1, i2 = pair_indices
        ref_idx = i1
        duv = records[i2].img_uv - records[i1].img_uv
        sigma, r13_meas, r23_meas, b13, b23, quality = disambiguate_signs(
            A, records[i1].Rs, duv, opts.z_shift_mm)
        log(f"    s1={records[i1].name}, s2={records[i2].name}, "
            f"Zd={opts.z_shift_mm:.6f} mm")
        log(f"    实测 r13={r13_meas:+.6f}, r23={r23_meas:+.6f}; "
            f"正交性幅值 |r13|={b13:.6f}, |r23|={b23:.6f}")
        log(f"    选定 sigma={sigma:+.0f}, 符号质量偏差={quality:.3f}")
        if quality > 0.3:
            log("    [警告] 实测幅值与正交性幅值偏差较大（>0.3），"
                "请确认 s1/s2 之间确实只沿板 Z 平移了给定距离。")

    # ---- 步骤 5：组装每张图的 R，作为 LM 初值 ----
    Rs0_ref = records[ref_idx].Rs
    b13, b23 = _base_third_components(Rs0_ref)
    R_ref0 = build_R(Rs0_ref, sigma * b13, sigma * b23)
    n_ref = R_ref0[:, 2]

    Rs0 = []
    for i, rec in enumerate(records):
        if i == ref_idx:
            Rs0.append(R_ref0)
        else:
            b13, b23 = _base_third_components(rec.Rs)
            sig = choose_sigma_for_view(rec.Rs, n_ref)
            Rs0.append(build_R(rec.Rs, sig * b13, sig * b23))

    ts0 = np.asarray([rec.t for rec in records], dtype=np.float64)
    state = LMState(float(A[0, 0]), float(A[1, 1]), float(A[0, 1]),
                    0.0, 0.0, np.asarray(Rs0), ts0)

    obj = records[0].obj_xy
    imgs = [rec.img_uv for rec in records]

    # ---- 步骤 6：LM 联合优化 ----
    log("  [步骤 7/7] LM 联合优化 alpha,beta,gamma,k1,k2 与每图 R,t ...")
    state, _ = lm_refine(state, obj, imgs, u0, v0, opts)

    # ---- 步骤 7：重建 R、统计误差 ----
    R_final = rebuild_Rs(state, ref_idx, sigma)
    if R_final[ref_idx][2, 2] > 0:
        log("    [警告] 参考位姿 r33 > 0，标定板法向背离相机。若实物是正面朝相机，"
            "说明 s1/s2 的 Z 位移方向与 z_shift_mm 的符号相反："
            "把 z_shift_mm 改成负值，或把 s1/s2 对调/重拍。")
    stats = _reprojection_stats(state, obj, imgs, u0, v0)

    A_final = np.array([[state.alpha, state.gamma, 0.0],
                        [0.0, state.beta, 0.0],
                        [0.0, 0.0, 1.0]], dtype=np.float64)

    return CalibResult(
        camera_name=camera_name,
        image_names=[rec.name for rec in records],
        pair_names=None,
        pair_indices=pair_indices,
        n_images=n,
        n_points=board.n_points,
        A=A_final,
        alpha=float(state.alpha),
        beta=float(state.beta),
        gamma=float(state.gamma),
        k1=float(state.k1),
        k2=float(state.k2),
        u0=float(u0),
        v0=float(v0),
        R_ref=R_final[ref_idx].copy(),
        t_ref=state.ts[ref_idx].copy(),
        ref_index=ref_idx,
        R_all=R_final,
        t_all=state.ts.copy(),
        zd=float(opts.z_shift_mm),
        rms=stats["rms"],
        mean_u=stats["mean_u"],
        std_u=stats["std_u"],
        mean_v=stats["mean_v"],
        std_v=stats["std_v"],
        max_err=stats["max_err"],
        per_image_rms=stats["per_image"],
        H_cond=cond,
        sign_sigma=sigma,
        r13_meas=float(r13_meas),
        r23_meas=float(r23_meas),
        sign_quality=float(quality),
    )


# ============================================================================
# 8. 真实图像入口的辅助函数
# ============================================================================

def select_pair(records: Sequence[ViewRecord],
                pair_spec: Optional[Sequence[str]],
                fallback: tuple[int, int] = (0, -1)) -> tuple[int, int]:
    """
    选择 s1/s2 图像对。

    优先：pair_spec 里的两个字符串（不区分大小写）作为文件名子串，
          例如 ("s1","s2")。
    退化：fallback 下标，默认第 1 张和最后 1 张（对应论文 25 张里的
          第 1 张和第 25 张）。
    """
    names = [rec.name for rec in records]
    if pair_spec is not None and len(pair_spec) == 2 and any(pair_spec):
        idx = []
        ok = True
        for s in pair_spec:
            matches = [i for i, nm in enumerate(names)
                       if s and s.lower() in nm.lower()]
            if not matches:
                ok = False
                break
            idx.append(matches[0])
        if ok and len(set(idx)) == 2:
            return idx[0], idx[1]

    n = len(records)
    i, j = fallback
    i = n + i if i < 0 else i
    j = n + j if j < 0 else j
    i = max(0, min(n - 1, i))
    j = max(0, min(n - 1, j))
    if i == j:
        j = (i + 1) % n
    return i, j


def _save_debug(gray: np.ndarray, path: Path, ordered: np.ndarray,
                cw: np.ndarray, tri, out_dir: str, camera_name: str):
    """把检测到的 49 点、四角、三角形画出来，方便排查识别问题。"""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for j, (u, v) in enumerate(ordered):
        cv2.circle(vis, (int(round(u)), int(round(v))), 4, (0, 0, 255), 1)
        if j in (0, 6, 42, 48):
            cv2.putText(vis, f"{j}", (int(round(u)) + 5, int(round(v)) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                        cv2.LINE_AA)
    for c in cw:
        cv2.circle(vis, (int(round(c[0])), int(round(c[1]))),
                   8, (0, 255, 0), 2)
    if tri is not None:
        cv2.drawMarker(vis, (int(round(tri[0])), int(round(tri[1]))),
                       (255, 0, 0), cv2.MARKER_CROSS, 16, 2)

    out = Path(out_dir) / f"{camera_name}_{path.stem}_ordered.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not imwrite_unicode(out, vis):
        log(f"    [警告] 无法写出调试图: {out}")


def calibrate_camera(camera_name: str, image_paths: Sequence[Path],
                     pair_spec: Optional[Sequence[str]],
                     opts: CalibOptions) -> CalibResult:
    """
    真实图像标定入口：识别 -> 排序 -> 求 H -> 交给 solve_calibration。
    """
    board = BoardSpec(opts.board_nx, opts.board_ny, opts.pitch_mm)

    # 人工覆盖表：{文件名: 0..3 或 "TL"/"TR"/"BR"/"BL"}
    override_map = {}
    if opts.order_override_json:
        with open(opts.order_override_json, "r", encoding="utf-8") as f:
            override_map = json.load(f)

    log(f"\n[{camera_name}] 开始处理 {len(image_paths)} 张图像 ...")
    records: list[ViewRecord] = []

    for path in image_paths:
        try:
            gray = read_gray(path)
            h, w = gray.shape

            log(f"  识别 {path.name} ...")
            centers, binary, det_info, det_score = detect_dots(
                gray, board, opts)
            log(f"    圆点检测: {det_info}")

            corners = _find_grid_corners(centers, board)
            if corners is None:
                raise ValueError("无法确定 4 个网格角点")
            pitch_px = _estimate_pitch_px(centers)

            override = override_map.get(path.name)
            if override is not None:
                tri, tri_method = None, "manual-override"
            else:
                tri, tri_method = find_triangle(binary, corners, pitch_px)

            ordered, obj, order_rms, k, cw = order_board_points(
                centers, board, tri, override)

            if order_rms > opts.order_rms_max_px:
                raise ValueError(
                    f"网格排序 RMS={order_rms:.3f}px 超过阈值 "
                    f"{opts.order_rms_max_px}px，可能是三角形角点识别错误")

            H, h_rms = fit_homography(obj, ordered)
            if h_rms > opts.homography_rms_max_px:
                raise ValueError(
                    f"H 拟合 RMS={h_rms:.3f}px 超过阈值 "
                    f"{opts.homography_rms_max_px}px")

            rec = ViewRecord(
                name=path.name, path=path,
                obj_xy=obj, img_uv=ordered,
                image_size=(w, h),
                H=H, h_rms=h_rms,
                order_rms=order_rms,
                triangle_corner=k,
                triangle_method=tri_method,
            )
            records.append(rec)

            log(f"    [OK] 49 点; 排序 RMS={order_rms:.3f}px; "
                f"H RMS={h_rms:.3f}px; 三角形={tri_method}; "
                f"原点角序号={k}")

            if opts.debug_dir:
                _save_debug(gray, path, ordered, cw, tri,
                            opts.debug_dir, camera_name)

        except Exception as exc:
            log(f"    [跳过] {path.name}: {exc}")
            if not opts.skip_bad_images:
                raise

    if len(records) < max(4, opts.min_images):
        raise RuntimeError(
            f"{camera_name}: 有效图像只有 {len(records)} 张，"
            f"至少需要 {max(4, opts.min_images)} 张。"
            "请看上面的 [跳过] 原因，或调低质量阈值/增加图像。")

    # 选择 s1/s2 图像对
    pair = select_pair(records, pair_spec)
    log(f"  {camera_name}: 使用 {len(records)} 张图; "
        f"s1/s2 对 = {records[pair[0]].name} / {records[pair[1]].name}")
    if pair_spec and all(pair_spec):
        names = [r.name.lower() for r in records]
        if not all(any(s.lower() in nm for nm in names) for s in pair_spec):
            log(f"  [警告] 未按文件名找到 {pair_spec}，已退回第 1 张/最后 1 张。")

    result = solve_calibration(records, pair, opts, camera_name=camera_name)
    result.pair_names = (records[pair[0]].name, records[pair[1]].name)
    return result


# ============================================================================
# 9. 结果打印与 JSON 导出
# ============================================================================

def _euler_zyx_deg(R: np.ndarray):
    """R = Rz(yaw) * Ry(pitch) * Rx(roll) 的欧拉角（度）。"""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def print_result(res: CalibResult, pixel_size_mm: float):
    """按用户要求，把内参、旋转、放大倍数、原点、畸变、误差全部打印到终端。"""
    np.set_printoptions(precision=6, suppress=True, linewidth=140)

    pair_str = ("None" if res.pair_names is None
                else f"{res.pair_names[0]} / {res.pair_names[1]}")

    log("")
    log("=" * 78)
    log(f"  远心相机 {res.camera_name} 标定结果")
    log("=" * 78)
    log(f"  有效图像数        : {res.n_images}")
    log(f"  每图控制点数      : {res.n_points}")
    log(f"  总控制点数        : {res.n_images * res.n_points}")
    log(f"  s1 / s2 图像对    : {pair_str}")
    log(f"  Z 向已知位移 Zd   : {res.zd:.6f} mm")
    log("")

    log("  [内参矩阵 A]  (单位: pixel/mm)")
    log(f"{res.A}")
    log("")
    log("  [A_tel]  (3x4，含主点/畸变中心，格式与硕士论文表 5-3 一致)")
    A4 = np.array([[res.alpha, res.gamma, 0.0, res.u0],
                   [0.0, res.beta, 0.0, res.v0],
                   [0.0, 0.0, 0.0, 1.0]])
    log(f"{A4}")
    log("")
    log(f"  alpha = {res.alpha:.6f} px/mm")
    log(f"  beta  = {res.beta:.6f} px/mm")
    log(f"  gamma = {res.gamma:.6f} px/mm")

    # 像元倾斜角：论文 Eq.(3) 中 gamma = -alpha*cot(theta)
    skew_deg = math.degrees(math.atan2(res.alpha, -res.gamma))
    log(f"  像元倾斜角 theta  = {skew_deg:.6f} deg  (理想 90 deg)")
    log("")

    log("  [放大倍数]")
    m_u = res.alpha * pixel_size_mm
    m_v = res.beta * pixel_size_mm
    log(f"  像元尺寸假设      : {pixel_size_mm:.8f} mm")
    log(f"  m_u = alpha * pixel_size = {m_u:.6f}")
    log(f"  m_v = beta  * pixel_size = {m_v:.6f}")
    log(f"  平均放大倍数       : {(m_u + m_v) / 2.0:.6f}")
    log(f"  像素当量          : {1.0 / res.alpha:.6f} mm/px (u), "
        f"{1.0 / res.beta:.6f} mm/px (v)")
    log("")

    log("  [原点位置]  (参考位姿 s1, 世界原点在相机系中的 tx,ty 及像素位置)")
    tx, ty = float(res.t_ref[0]), float(res.t_ref[1])
    x0 = res.alpha * tx + res.gamma * ty
    y0 = res.beta * ty
    r2_0 = x0 * x0 + y0 * y0
    rad0 = 1.0 + res.k1 * r2_0 + res.k2 * r2_0 * r2_0
    u_origin = res.u0 + x0 * rad0
    v_origin = res.v0 + y0 * rad0
    log(f"  (tx, ty)          = ({tx:+.6f}, {ty:+.6f}) mm")
    log(f"  世界原点投影像素   = (u0 + ...) = ({u_origin:.4f}, {v_origin:.4f}) px")
    log(f"  主点/畸变中心      = ({res.u0:.4f}, {res.v0:.4f}) px")
    log("")

    log("  [畸变系数]  径向模型: u~ = u0 + x*(1 + k1*r^2 + k2*r^4), r 用像素")
    k1_mm = res.k1 / (pixel_size_mm ** 2)
    k2_mm = res.k2 / (pixel_size_mm ** 4)
    log(f"  像素制: k1 = {res.k1:.6e},  k2 = {res.k2:.6e}")
    log(f"  毫米制: k1 = {k1_mm:.6e},  k2 = {k2_mm:.6e}  (r 用 mm)")
    log("")

    log("  [外参旋转矩阵 R]  (参考位姿 s1, 世界/板坐标系 -> 相机坐标系)")
    log(f"{res.R_ref}")
    yaw, pitch, roll = _euler_zyx_deg(res.R_ref)
    log(f"  ZYX 欧拉角: yaw={yaw:+.4f} deg, pitch={pitch:+.4f} deg, "
        f"roll={roll:+.4f} deg")
    log(f"  板法向在相机系中的 z 分量 r33 = {res.R_ref[2, 2]:+.6f}")
    log("")

    log("  [重投影误差]")
    log(f"  RMS               = {res.rms:.6f} px")
    log(f"  u 方向 mean/std   = {res.mean_u:+.6f} / {res.std_u:.6f} px")
    log(f"  v 方向 mean/std   = {res.mean_v:+.6f} / {res.std_v:.6f} px")
    log(f"  最大点误差        = {res.max_err:.6f} px")
    log(f"  H 矩阵条件数      = {res.H_cond:.3e}")
    log("")
    log("  每张图的 RMS (px):")
    for nm, e in zip(res.image_names, res.per_image_rms):
        log(f"    {nm:>24s}: {e:.6f}")
    log("")

    if res.rms > 0.5:
        log("  [警告] 重投影 RMS > 0.5 px（硕士论文/博士论文验收线）。"
            "建议检查标定板姿态多样性、圆点排序和畸变模型。")
    if res.max_err > 5.0:
        log("  [警告] 存在 > 5 px 的个别点，可能有错点/错序；"
            "可查看 --debug-dir 输出的标注图。")
    log("=" * 78)


def print_comparison(res2: CalibResult, res3: CalibResult,
                     assume_common_reference: bool = True):
    """打印 c2/c3 的相对旋转与光轴夹角。"""
    log("")
    log("=" * 78)
    log("  双目关系 (c2 / c3)")
    log("=" * 78)

    if not assume_common_reference:
        log("  配置为 c2/c3 的 s1 不是同一板位姿，无法给出有意义的相对位姿。")
        log("  如需相对旋转，请让两台相机同时拍摄同一个 s1 位姿。")
        log("=" * 78)
        return

    R_rel = res3.R_ref @ res2.R_ref.T
    ang = rotation_angle_deg(np.eye(3), R_rel)

    # 相机 z 轴在世界系中的方向 = R 的第三行
    z2 = res2.R_ref[2, :]
    z3 = res3.R_ref[2, :]
    axis_ang = math.degrees(math.acos(float(np.clip(z2 @ z3, -1.0, 1.0))))

    log("  R_c2->c3 = R_c3 * R_c2^T (相机 c2 坐标系 -> 相机 c3 坐标系):")
    log(f"{R_rel}")
    log(f"  两相机旋转矩阵夹角       : {ang:.6f} deg")
    log(f"  两相机光轴夹角           : {axis_ang:.6f} deg")
    log("  说明：只有 c2/c3 的 s1 是同一时刻、同一板位姿时，这两个数才有物理意义。")
    log("=" * 78)


def result_to_dict(res: CalibResult) -> dict:
    """把结果转成可 JSON 序列化的 dict。"""
    return {
        "camera": res.camera_name,
        "images": res.image_names,
        "pair": list(res.pair_names) if res.pair_names else None,
        "n_images": res.n_images,
        "n_points_per_image": res.n_points,
        "A": res.A.tolist(),
        "A_tel_3x4": [[res.alpha, res.gamma, 0.0, res.u0],
                      [0.0, res.beta, 0.0, res.v0],
                      [0.0, 0.0, 0.0, 1.0]],
        "alpha_px_per_mm": res.alpha,
        "beta_px_per_mm": res.beta,
        "gamma_px_per_mm": res.gamma,
        "k1_pixel": res.k1,
        "k2_pixel": res.k2,
        "u0": res.u0,
        "v0": res.v0,
        "R_ref": res.R_ref.tolist(),
        "t_ref_mm": res.t_ref.tolist(),
        "R_all": [R.tolist() for R in res.R_all],
        "t_all_mm": res.t_all.tolist(),
        "zd_mm": res.zd,
        "reprojection": {
            "rms_px": res.rms,
            "mean_u": res.mean_u,
            "std_u": res.std_u,
            "mean_v": res.mean_v,
            "std_v": res.std_v,
            "max_px": res.max_err,
            "per_image_rms": res.per_image_rms,
        },
        "H_condition": res.H_cond,
        "sign": {
            "sigma": res.sign_sigma,
            "r13_meas": res.r13_meas,
            "r23_meas": res.r23_meas,
            "quality": res.sign_quality,
        },
    }
