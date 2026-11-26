# -*- coding: utf-8 -*-
"""
三轴平台回原点步数解算（自包含版）
===============================================================================

输入两台远心相机同时拍摄的标定板图像（cv2 / numpy 数组），输出让标定板
中心回到世界原点的三轴步进电机步数（带正负）。

本文件已把原来 core.py 里的圆点检测算法（Otsu 二值化、轮廓筛选、7x7 网格
打分、亚像素质心修正）全部集成进来，不再 import core。

标定参数直接写在下面，运行时不再读取 world_calibration_result.json。
重新标定后，把本文件开头的常量替换成新的标定结果即可。

优化
----
* ROI：首次调用用全图识别；之后以上一帧识别到的板中心为中心裁剪大窗口，
  只在小图上做二值化和轮廓提取。ROI 内识别失败会自动回退全图。
* 并行：LL/LR 两张图用固定线程池同时识别。

原理
----
1. 两张图分别 Otsu 二值化并识别 49 个圆点，取质心；7x7 奇数网格的质心
   正好落在中心圆点上，即“标定板中心点”。
2. 用每台相机的内参把像素换算成该相机的毫米坐标 (Xc,Yc)。
3. 由两台相机的相对旋转 R32 和平移 t 联立解出中心点在相机 2 坐标系中的
   三维坐标 P。远心相机单目看不到深度，LR 相机补上。
4. 用 world_from_camera 和原点得到 P_world。
5. 当前中心点相对原点的位移是 P_world，要回到原点就需要产生 -P_world
   的位移；各轴步数 = -P_world[i] / step_mm_per_step[i]。

用法
----
    import cv2
    from solve_steps import solve_steps

    img_ll = cv2.imread("LL.jpg")      # BGR 或灰度均可
    img_lr = cv2.imread("LR.jpg")
    steps = solve_steps(img_ll, img_lr)
    # steps = {'x': -199, 'y': -3, 'z': -9}
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np


# ============================================================================
# 0. 标定参数（来自 world_calibration_result.json，直接写死在程序里）
# ============================================================================

@dataclass(frozen=True)
class TelecentricCamera:
    """单台远心相机内参。"""

    name: str
    alpha: float          # px/mm
    beta: float           # px/mm
    gamma: float          # px/mm
    k1: float             # 径向畸变 k1（像素单位）
    k2: float             # 径向畸变 k2（像素单位）
    u0: float             # 主点 u, px
    v0: float             # 主点 v, px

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


@dataclass(frozen=True)
class WorldCalibration:
    """一套完整的回原点解算参数。"""

    # ---- 标定板 ----
    board_nx: int
    board_ny: int
    pitch_mm: float

    # ---- 两台相机（LL = c2，LR = c3）----
    ll_camera: TelecentricCamera
    lr_camera: TelecentricCamera

    # ---- 双目标定：P_c3 = R32 @ P_c2 + t32 ----
    R32: np.ndarray                 # 3x3
    t32_mm: np.ndarray              # (3,)

    # ---- 世界系（坐标系 = 相机 2）----
    origin_camera_mm: np.ndarray    # (3,) 世界原点在相机2系中的位置
    world_from_camera: np.ndarray   # 3x3，P_world = W @ (P_cam2 - origin)

    # ---- 各轴每 1 个电机步的位移，mm ----
    step_mm_per_step: dict[str, float]

    def required_steps(self, P_world: np.ndarray) -> dict[str, int]:
        """当前点回到原点需要的三轴步数（整数，带正负）。"""
        steps: dict[str, int] = {}
        for i, axis in enumerate("xyz"):
            step_mm = float(self.step_mm_per_step[axis])
            if step_mm <= 1e-12:
                raise ValueError(f"轴 {axis} 的 step_mm_per_step 无效: {step_mm}")
            steps[axis] = int(round(-float(P_world[i]) / step_mm))
        return steps


CALIBRATION = WorldCalibration(
    board_nx=7,
    board_ny=7,
    pitch_mm=0.125,

    ll_camera=TelecentricCamera(
        name="c2",
        alpha=524.7523615372568,
        beta=527.5160696112129,
        gamma=1.7060158993288006,
        k1=1.308663393373753e-08,
        k2=-3.984875791656601e-14,
        u0=512.0,
        v0=384.0,
    ),
    lr_camera=TelecentricCamera(
        name="c3",
        alpha=524.7585383807749,
        beta=525.3596872799121,
        gamma=0.23570408548327873,
        k1=-2.024475527900645e-09,
        k2=4.124993004229165e-15,
        u0=512.0,
        v0=384.0,
    ),

    R32=np.array([
        [0.09926068588202798, 9.89786287612282e-05, -0.9950614586252751],
        [-0.018509495130952455, 0.9998271584740271, -0.0017469309516682046],
        [0.9948892977754994, 0.018591486787873864, 0.09924536155805838],
    ], dtype=np.float64),
    t32_mm=np.array([
        0.5987323024668647,
        -0.1265398453474271,
        0.41369061554708275,
    ], dtype=np.float64),

    origin_camera_mm=np.array([
        -0.41879126297159863,
        0.1592304057777856,
        0.0,
    ], dtype=np.float64),
    # 2026-11-25：由 new/ 双向全行程数据重新标定
    world_from_camera=np.array([
        [-0.0637528656253223, -0.9997147208272674, -0.18142251372313842],
        [-0.9226632206867624, -0.02763925163345007, 0.3983872069423391],
        [-0.5004269327091269, -0.0013301138825312993, -0.8927047014123938],
    ], dtype=np.float64),

    step_mm_per_step={
        "x": 0.00019761997971102472,
        "y": 0.0001949875239246268,
        "z": 6.869026168977367e-05,
    },
)


# ============================================================================
# 1. 运行参数
# ============================================================================

# ROI 尺寸（像素）。先设大一点试验，确认标定板始终在窗口内后再缩小。
# 首次调用（或 ROI 内识别失败）使用全图。
ROI_WIDTH = 800
ROI_HEIGHT = 600

# 两台相机的图各用一个线程；线程池复用，避免每次调用创建线程。
_EXECUTOR = ThreadPoolExecutor(max_workers=2,
                               thread_name_prefix="solve-steps")

# 上一帧识别到的板中心（全图像素坐标），用于下一帧的 ROI。
_LAST_PIXEL_CENTER: dict[str, np.ndarray] = {}


def reset_roi() -> None:
    """清空 ROI 跟踪状态，下一次调用重新用全图识别。"""
    _LAST_PIXEL_CENTER.clear()


# ============================================================================
# 2. 标定板与检测参数
# ============================================================================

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
        返回 49 个圆点在板坐标系下的 (X,Y)，单位 mm，行优先排列。
        """
        xs = np.arange(self.nx, dtype=np.float64) * self.pitch_mm
        ys = np.arange(self.ny, dtype=np.float64) * self.pitch_mm
        return np.array([[x, y] for y in ys for x in xs], dtype=np.float64)


@dataclass
class DetectOptions:
    """圆点检测参数（只保留 solve_steps 用到的字段）。"""

    dot_min_area: Optional[float] = None      # None = 按全图尺寸自动估计
    dot_max_area: Optional[float] = None      # None = 按全图尺寸自动估计
    dot_min_axis_ratio: float = 0.55          # 椭圆长短轴比下限


# ============================================================================
# 3. 圆点检测算法（从 core.py 集成）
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

    (a) 凸包 + 最大面积四边形：49 个点的凸包顶点就是点阵边界；面积最大的
        四边形一定由 4 个角点组成。
    (b) minAreaRect + 最近圆点：作为备选，点阵接近正交时很好用。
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
            # 面积与最大值相差 1% 以内的都保留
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


def _order_cw(corners: np.ndarray) -> np.ndarray:
    """
    把 4 个角点按"图像上看到的顺时针"排序（左上 -> 右上 -> 右下 -> 左下）。
    """
    c = corners.mean(axis=0)
    ang = np.arctan2(corners[:, 1] - c[1], corners[:, 0] - c[0])
    return corners[np.argsort(ang)]


def _match_nearest(pred: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """
    把预测的 49 个点逐一匹配到最近的实测点（贪心、不重复）。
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


def _corner_grid_rms(pts: np.ndarray, corners: np.ndarray,
                     board: BoardSpec) -> float:
    """
    给定一组四角，尝试 8 种"理想角点 -> 图像四角"的对应关系
    （4 个循环移位 × 顺/逆时针），用四角单应预测全部 49 点，
    返回与最近实测点的最小 RMS。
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


def _grid_score(pts: np.ndarray, board: BoardSpec) -> float:
    """
    给一组 n 个点打"规则 7x7 网格"分数：对每组四角候选、每种角点对应
    关系都做一次四角单应预测，返回最小 RMS。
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
    圆点轮廓其实是白色区域里的"洞"，但圆点本身仍是暗的。灰度质心修正
    必须知道圆点真实的明暗，否则会把中心推反。这里直接比较圆心小窗口
    与周围圆环的平均灰度。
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


def detect_dots(gray: np.ndarray, board: BoardSpec, opts: DetectOptions):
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
    # 明暗由灰度直接判断，不能沿用二值化极性
    dark_dots = _dots_are_dark(gray, pts, pitch_px)
    pts = _refine_centers(gray, pts, dark_dots=dark_dots,
                          radius=0.35 * pitch_px)
    return pts, binary, info, score


# ============================================================================
# 4. 图像处理与 ROI
# ============================================================================

def _to_gray(image) -> np.ndarray:
    """把 cv2 图像（BGR/BGRA/灰度 numpy 数组）转成 uint8 灰度图。"""
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"需要 cv2 图像（numpy 数组），实际是 {type(image).__name__}")

    arr = image
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif channels == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"不支持 {channels} 通道的图像")
    elif arr.ndim != 2:
        raise ValueError(f"图像维度应为 2 或 3，实际 {arr.ndim}")

    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _fix_area_range(opts: DetectOptions,
                    full_shape) -> DetectOptions:
    """
    按整幅图尺寸固定圆点面积范围。

    detect_dots 默认按当前输入图的短边估算面积范围；裁剪 ROI 后短边变了，
    门限会跟着变。这里在裁剪前按全图尺寸算好，保证 ROI 检测与全图检测
    使用同一套面积门限。
    """
    h, w = full_shape[:2]
    min_area = max(8.0, (min(h, w) / 80.0) ** 2)
    max_area = (min(h, w) / 10.0) ** 2
    return replace(opts, dot_min_area=min_area, dot_max_area=max_area)


def _roi_bounds(full_shape, center) -> tuple[int, int, int, int] | None:
    """以 center 为中心取 ROI；center 为空或 ROI 覆盖全图时返回 None。"""
    if center is None:
        return None

    h, w = full_shape[:2]
    rw = min(ROI_WIDTH, w)
    rh = min(ROI_HEIGHT, h)
    if rw >= w and rh >= h:
        return None

    cx, cy = float(center[0]), float(center[1])
    x0 = int(round(cx - rw / 2.0))
    y0 = int(round(cy - rh / 2.0))
    x0 = max(0, min(x0, w - rw))
    y0 = max(0, min(y0, h - rh))
    return x0, y0, x0 + rw, y0 + rh


def _center_in_gray(gray: np.ndarray, cam: TelecentricCamera,
                    board: BoardSpec, opts: DetectOptions,
                    roi) -> tuple[np.ndarray, np.ndarray]:
    """在灰度图（或 ROI）里找 49 点质心，返回 (相机mm质心, 全图像素质心)。"""
    offset_x = offset_y = 0
    if roi is not None:
        x0, y0, x1, y1 = roi
        gray = gray[y0:y1, x0:x1]
        offset_x, offset_y = x0, y0

    centers, _binary, _info, _score = detect_dots(gray, board, opts)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    if len(centers) != board.n_points:
        raise RuntimeError(
            f"输入图像只识别到 {len(centers)} 个点，"
            f"期望 {board.n_points} 个")

    # ROI 内的坐标加回全图偏移，相机内参的主点是按全图定义的
    centers[:, 0] += offset_x
    centers[:, 1] += offset_y

    xy = np.empty_like(centers)
    for i, (u, v) in enumerate(centers):
        xy[i, 0], xy[i, 1] = cam.pixel_to_cam_xy(float(u), float(v))
    return xy.mean(axis=0), centers.mean(axis=0)


def _locate_center(image: np.ndarray, cam: TelecentricCamera,
                   board: BoardSpec, opts: DetectOptions,
                   roi) -> tuple[np.ndarray, np.ndarray]:
    """先在 ROI 内识别；失败（板移出窗口等）自动回退全图。"""
    gray = _to_gray(image)
    opts = _fix_area_range(opts, gray.shape)

    if roi is not None:
        try:
            return _center_in_gray(gray, cam, board, opts, roi)
        except Exception:
            pass
    return _center_in_gray(gray, cam, board, opts, None)


# ============================================================================
# 5. 解算
# ============================================================================

def solve_steps(ll_image: np.ndarray, lr_image: np.ndarray,
                calib: WorldCalibration = CALIBRATION) -> dict[str, int]:
    """
    输入 LL/LR 两台相机的 cv2 图像，返回回到原点所需的三轴步数。

    返回：{'x': int, 'y': int, 'z': int}，正负号已包含在内。
    """
    for name, image in (("ll_image", ll_image), ("lr_image", lr_image)):
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"{name} 需要 cv2 图像（numpy 数组），"
                f"实际是 {type(image).__name__}")

    board = BoardSpec(calib.board_nx, calib.board_ny, calib.pitch_mm)
    opts = DetectOptions(dot_min_axis_ratio=0.35)

    # 两台相机完全独立，丢进线程池同时识别
    ll_roi = _roi_bounds(ll_image.shape, _LAST_PIXEL_CENTER.get("ll"))
    lr_roi = _roi_bounds(lr_image.shape, _LAST_PIXEL_CENTER.get("lr"))
    futures = [
        _EXECUTOR.submit(_locate_center, ll_image, calib.ll_camera,
                         board, opts, ll_roi),
        _EXECUTOR.submit(_locate_center, lr_image, calib.lr_camera,
                         board, opts, lr_roi),
    ]

    results = []
    errors = []
    for future in futures:
        try:
            results.append(future.result())
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]

    (c2, px2), (c3, px3) = results
    _LAST_PIXEL_CENTER["ll"] = px2
    _LAST_PIXEL_CENTER["lr"] = px3

    # P_c3 = R32 @ P_c2 + t32；每台相机只观测到 P 的前两个分量。
    A = np.vstack([np.eye(3)[:2], calib.R32[:2, :]])
    b = np.array([c2[0], c2[1],
                  c3[0] - calib.t32_mm[0],
                  c3[1] - calib.t32_mm[1]], dtype=np.float64)
    if np.linalg.matrix_rank(A) < 3:
        raise RuntimeError(
            "两台相机的相对旋转退化（绕光轴旋转），无法解算深度")

    P_cam2, *_ = np.linalg.lstsq(A, b, rcond=None)

    # 当前中心点在世界坐标系中的坐标（原点 = origin_camera_mm）
    P_world = calib.world_from_camera @ (P_cam2 - calib.origin_camera_mm)

    # 回到原点需要 -P_world 的位移
    return calib.required_steps(P_world)
