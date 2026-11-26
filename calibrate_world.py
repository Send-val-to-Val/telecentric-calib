# -*- coding: utf-8 -*-
"""
三轴步进平台 + 双远心相机的世界坐标系标定
===============================================================================

用途
----
用“每个轴每走 100 个电机步、两台相机各拍一张标定板”的数据，标定出：

    像素坐标  ->  相机 2 坐标系三维点  ->  三轴平台世界坐标


为什么改成现在这套算法（v2）
----------------------------
v1 直接复用 calibration_result.json 里每台相机的 R_ref / t_ref，把它们当成
“标定板 -> 相机”的位姿去反算三维点。这个前提只在**拍相机标定图那一刻的
标定板姿态**下成立。实测：相机标定时标定板与两台相机光轴的夹角是
40.3° / 46.1°，而拍三轴数据时变成 33.3° / 56.8°（板被重新装过一次），
于是 v1 的四平面反算被系统性扭曲，再投影误差 68~114 px，轴方向也全错。

v2 不再使用任何“板位姿”假设，只用两个**严格成立**的量：

  1. 单台远心相机的内参（alpha/beta/gamma/u0/v0/k1/k2）——与板姿态无关；
  2. 两台相机之间的相对旋转 R32（calibration_result.json 的 stereo 段）。

对每一步 k，把 49 个圆点换算到各相机自己的毫米坐标 (Xc,Yc)，取质心。
质心位移 Δ2（相机2）、Δ3（相机3）满足

    Δ3 = R32 @ Δ2

而单台远心相机只能观测位移的 (X,Y) 两个分量，深度分量观测不到。于是

    Δ2 = (d2x, d2y, c)
    R32[:2,:] @ Δ2 = Δ3          (两个方程)
    共 4 个方程解 3 个未知数 -> 最小二乘

第二个相机补上了第一台看不到的深度。这条位移**完全不需要点排序、
不需要识三角形、不需要板位姿**，因此对 v1 踩过的坑天然免疫。

世界原点 O 取参考组/参考步里**49 点质心的三维位置**：
7x7 奇数网格的质心正好落在中心那个圆点上，是板上一个真实存在的点，
而且两台相机都能无歧义地定位它（不需要点对应）。其沿相机2光轴的
深度在远心模型下不可观测，按与 calibration_result.json 中 tz=0 相同的
约定取 0（可用 origin_depth_mm 改）。

重要假设
--------
* 相机固定，标定板随三轴平台移动；若实际是相机在动、板不动，
  测出来的轴方向会反向，可用 axis_signs 翻符号；
* 每个位置要等平台停稳后再拍，LL/LR 尽量同时触发；
* 相机标定后不要再动**相机**；标定板可以动（v2 不依赖板位姿）；
* 两台相机之间的相对旋转 R32 在拍三轴数据时要与相机标定时一致。


数据目录（拍完后改下面 WorldCalibConfig 里的 x_dir/y_dir/z_dir）
-----------------------------------------------------------------
    x/g1/LL_0.jpg  LR_0.jpg  LL_1.jpg ...       # 平铺命名
或
    x/g1/LL/0.jpg 1.jpg ...                     # 子文件夹命名
    x/g1/LR/0.jpg 1.jpg ...

程序按文件名里的数字配对 LL/LR；没有数字则按自然排序配对。
文件名里的数字是**拍摄序号**（0, 1, 2, ...），相邻序号之间平台走了
motor_steps_per_capture=100 个电机步；电机的绝对位置 = 序号 * 100。


输出
----
    world_calibration_result.json

给伺服/上位机直接用的量（坐标系 = 相机 2 的相机坐标系）：

    stereo.R_c2_to_c3 / stereo.t_c2_to_c3_mm
    frame.origin_camera_mm               # 世界原点在相机2系中的位置
    frame.camera_from_world_raw          # 3x3，列 = 世界轴在相机2系中的方向
    frame.world_from_camera_raw          # 3x3 = inverse(camera_from_world_raw)
    frame.camera_from_world_orthonormal  # 正交化版本
    frame.world_from_camera_orthonormal
    frame.world_from_camera_4x4_raw      # 4x4 齐次矩阵
    axes.x.step_mm_per_step / axes.y... / axes.z...
                                         # 每个“电机步”的位移（不是每张照片）
    cameras                              # 两台相机的内参（文件自包含）
    pixel_to_world_procedure             # 像素 -> 世界坐标的步骤说明
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

import core
from reconstruct_world import CameraModel

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================================================================
# 0. 用户配置区（拍完数据后只需要改这里）
# ============================================================================

_HERE = Path(__file__).resolve().parent


@dataclass
class WorldCalibConfig:
    """世界坐标系标定配置。xyz 文件夹路径就是预留的填空项。"""

    # ===== 三个轴的数据文件夹：拍完后填这里 =====
    x_dir: str = r"C:\Users\jack2\Desktop\微视觉\telecentric_calib\captures\x"
    y_dir: str = r"C:\Users\jack2\Desktop\微视觉\telecentric_calib\captures\y"
    z_dir: str = r"C:\Users\jack2\Desktop\微视觉\telecentric_calib\captures\z"

    # ===== 相机标定结果（之前已经标好的内外参） =====
    calib_json: str = str(_HERE / "calibration_result.json")
    ll_key: str = "c2"
    lr_key: str = "c3"

    # ===== 标定板 =====
    board_nx: int = 7
    board_ny: int = 7
    pitch_mm: float = 0.125

    # ===== 数据组织 =====
    ll_subdir: str = "LL"
    lr_subdir: str = "LR"
    image_exts: tuple = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")

    # 相邻两张照片之间步进电机走了多少步。
    # 文件名里的序号只是“拍摄序号”0,1,2,...，对应电机位置
    # 0,100,200,...；拟合斜率要除以它才是 mm/电机步。
    motor_steps_per_capture: int = 100

    steps_per_axis: int = 5         # 每组拍摄位置数的提示值，不强制
    groups_per_axis: int = 5        # 每组数的提示值，不强制

    # ===== 参考点 / 世界原点 =====
    reference_axis: str = "x"
    reference_group: str = ""       # 空 = 该轴第一组
    reference_step: Optional[int] = None   # None = 该组第一步
    # 原点沿相机2光轴的深度：远心模型下不可观测，按约定取 0
    origin_depth_mm: float = 0.0

    # ===== 轴方向符号（平台正向与数据步号正向不一致时改 -1） =====
    axis_signs: tuple = (1, 1, 1)   # (x, y, z)

    # ===== 质量控制 =====
    match_max_frac_pitch: float = 0.45   # 平移对齐后最近邻残差 / 点距 的上限
    stereo_warn: float = 0.05       # 立体残差/位移 的警告阈值
    stereo_hard: float = 0.25       # 超过则丢弃该步
    line_rms_warn_mm: float = 0.005
    board_rotation_warn_deg: float = 0.5
    direction_scatter_warn_deg: float = 0.2
    # 各 group 的 mm/电机步 标准差；0.02 µm 对应每张 100 步时的 0.002 mm
    step_mm_std_warn: float = 0.00002
    nonorthogonality_warn_deg: float = 1.0
    board_tilt_warn_deg: float = 2.0

    # ===== 图像预处理回退 =====
    # captures_processed/ 里有同名图时，原图识别失败就自动改用处理后的图
    use_processed_fallback: bool = True

    # ===== 输出 =====
    json_out: str = str(_HERE / "world_calibration_result.json")
    verbose: bool = True


# ============================================================================
# 1. 数据结构
# ============================================================================

@dataclass
class StepObservation:
    step: int
    ll_name: str
    lr_name: str
    ll_source: str             # 实际使用的图片路径（原图或预处理图）
    lr_source: str
    c2: np.ndarray             # (2,) 49 点质心，相机2 毫米坐标
    c3: np.ndarray             # (2,) 49 点质心，相机3 毫米坐标
    d2: np.ndarray             # (2,) 相对第一步的质心位移，相机2 mm
    d3: np.ndarray             # (2,) 相对第一步的质心位移，相机3 mm
    D: np.ndarray              # (3,) 相对第一步的位移，相机2 相机坐标系
    stereo_residual_mm: float  # |R32 @ D - Δ3|，立体一致性残差
    rot2_deg: float            # 相机2 视野内点阵的转角（检查板/平台转动）
    rot3_deg: float
    scale2: float              # 点阵尺度变化（检查放大率漂移）
    scale3: float
    match_max_mm: float        # 步间最近邻匹配的最大位移
    n_ll: int
    n_lr: int
    uv2: np.ndarray            # (49,2) LL 像素坐标（LM 精化用）
    uv3: np.ndarray            # (49,2) LR 像素坐标


@dataclass
class GroupResult:
    axis: str
    group: str
    steps: list[StepObservation]
    v: np.ndarray              # (3,) mm / step
    step_mm: float
    direction: np.ndarray
    line_rms_mm: float
    rotation_max_deg: float
    scale_drift_max: float
    skipped: list[str] = field(default_factory=list)


@dataclass
class AxisResult:
    axis: str
    groups: list[GroupResult]
    v_mean: np.ndarray
    direction: np.ndarray
    step_mm: float
    direction_scatter_deg: float
    step_mm_std: float
    line_rms_mm: float
    rotation_max_deg: float


# ============================================================================
# 2. 文件发现与配对
# ============================================================================

def _natural_key(text: str):
    """让 2.jpg 排在 10.jpg 前面。"""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", text)]


def _step_number(path: Path) -> Optional[int]:
    """从文件名取第一个整数作为步号；没有则返回 None。"""
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _list_images(directory: Path, exts) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir()
         if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: _natural_key(p.name))


def _pair_by_number(ll_imgs: list[Path],
                    lr_imgs: list[Path]) -> list[tuple[int, Path, Path]]:
    """优先按文件名里的步号配对；步号不全或重复时退回自然排序配对。"""
    ll_nums = [_step_number(p) for p in ll_imgs]
    lr_nums = [_step_number(p) for p in lr_imgs]
    ok = (all(n is not None for n in ll_nums)
          and all(n is not None for n in lr_nums)
          and len(set(ll_nums)) == len(ll_nums)
          and len(set(lr_nums)) == len(lr_nums)
          and set(ll_nums) == set(lr_nums))
    if ok:
        lr_map = {n: p for n, p in zip(lr_nums, lr_imgs)}
        return [(n, p, lr_map[n]) for n, p in sorted(zip(ll_nums, ll_imgs))]

    if len(ll_imgs) != len(lr_imgs):
        raise ValueError(
            f"LL/LR 图片数量不一致: {len(ll_imgs)} vs {len(lr_imgs)}，"
            "且文件名里没有可配对的步号")
    return [(i, a, b) for i, (a, b) in enumerate(zip(ll_imgs, lr_imgs))]


def pair_step_images(group_dir: Path,
                     cfg: WorldCalibConfig) -> list[tuple[int, Path, Path]]:
    """
    返回 [(step, ll_path, lr_path), ...]，按 step 升序。

    支持两种布局：
      group/LL/*.jpg + group/LR/*.jpg
      group/LL_*.jpg + group/LR_*.jpg
    """
    ll_dir = group_dir / cfg.ll_subdir
    lr_dir = group_dir / cfg.lr_subdir

    if ll_dir.is_dir() and lr_dir.is_dir():
        ll_imgs = _list_images(ll_dir, cfg.image_exts)
        lr_imgs = _list_images(lr_dir, cfg.image_exts)
        if not ll_imgs or not lr_imgs:
            raise ValueError(f"{group_dir} 的 LL/LR 子文件夹里没有图片")
        return _pair_by_number(ll_imgs, lr_imgs)

    all_imgs = _list_images(group_dir, cfg.image_exts)
    ll_imgs = [p for p in all_imgs if p.stem.lower().startswith("ll")]
    lr_imgs = [p for p in all_imgs if p.stem.lower().startswith("lr")]
    if not ll_imgs or not lr_imgs:
        raise ValueError(
            f"{group_dir} 下既没有 {cfg.ll_subdir}/{cfg.lr_subdir} 子文件夹，"
            "也没有以 LL/LR 开头的图片")
    return _pair_by_number(ll_imgs, lr_imgs)


def find_groups(axis_dir: Path) -> list[Path]:
    if not axis_dir.is_dir():
        raise FileNotFoundError(
            f"轴数据文件夹不存在: {axis_dir}\n"
            "请按文档建立 x/g1/LL_0.jpg, x/g1/LR_0.jpg ... 的目录结构，"
            "或修改 WorldCalibConfig 里的路径")
    groups = sorted(
        (p for p in axis_dir.iterdir()
         if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: _natural_key(p.name))
    if not groups:
        raise FileNotFoundError(f"轴数据文件夹里没有 group 子文件夹: {axis_dir}")
    return groups


# ============================================================================
# 3. 单张图识别 -> 相机毫米坐标
# ============================================================================

def _processed_candidate(path: Path) -> Optional[Path]:
    """captures/x/g1/LL_0.jpg -> captures_processed/x/g1/LL_0.png（存在才返回）"""
    parts = list(path.parts)
    for i, part in enumerate(parts):
        if part == "captures":
            cand_dir = Path(*parts[:i], "captures_processed", *parts[i + 1:-1])
            for ext in (".png", ".bmp", ".jpg", ".tif", ".tiff"):
                cand = cand_dir / (path.stem + ext)
                if cand.is_file():
                    return cand
            return None
    return None


def detect_centers(path: Path, board: core.BoardSpec,
                   opts: core.CalibOptions) -> np.ndarray:
    """识别一张标定板图，返回 (n,2) 像素坐标（顺序无关）。"""
    gray = core.read_gray(path)
    centers, _binary, _info, _score = core.detect_dots(gray, board, opts)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    if len(centers) != board.n_points:
        raise ValueError(f"只识别到 {len(centers)} 个点，期望 {board.n_points}")
    return centers


def detect_with_fallback(path: Path, board: core.BoardSpec,
                         opts: core.CalibOptions,
                         cfg: WorldCalibConfig) -> tuple[np.ndarray, Path]:
    """先认原图；失败且处理后的副本存在时改用预处理图。"""
    try:
        return detect_centers(path, board, opts), path
    except Exception as exc:
        if not cfg.use_processed_fallback:
            raise
        alt = _processed_candidate(path)
        if alt is None:
            raise
        reason = str(exc).splitlines()[0]
        print(f"    [提示] {path.name} 原图识别失败（{reason}），改用 "
              f"{'/'.join(alt.parts[-2:])}")
        return detect_centers(alt, board, opts), alt


def to_cam_mm(cam: CameraModel, uv: np.ndarray) -> np.ndarray:
    """像素 (n,2) -> 该相机自己的毫米坐标 (n,2)。"""
    out = np.empty((len(uv), 2), dtype=np.float64)
    for i in range(len(uv)):
        out[i, 0], out[i, 1] = cam.pixel_to_cam_xy(uv[i, 0], uv[i, 1])
    return out


# ============================================================================
# 4. 轴估计：质心位移 + 相对旋转
# ============================================================================

def _match_nearest(base: np.ndarray, cur: np.ndarray):
    """
    把 cur 的每个点匹配到 base 里最近的点。

    先用质心差把 cur 整体平移回去再匹配，否则累计位移超过半个点距
    （0.0625 mm）以后最近邻就会配错——这是“每张只走 0.02 mm
    （100 个电机步）、但第 3 张已经累计 0.06 mm”时必须做的预处理。
    """
    shifted = cur - cur.mean(axis=0) + base.mean(axis=0)
    d = np.linalg.norm(shifted[:, None, :] - base[None, :, :], axis=2)
    idx = np.argmin(d, axis=1)
    if len(set(idx.tolist())) != len(idx):
        raise ValueError("步间点匹配失败：有多个点匹配到同一个基准点")
    max_d = float(d[np.arange(len(idx)), idx].max())
    return idx, max_d


def _affine_check(base: np.ndarray, cur: np.ndarray):
    """
    拟合 cur ≈ base @ M.T + b，返回 (转角deg, 尺度, rms_mm, max_match_mm)。

    转角/尺度用来发现“平台在动的时候标定板跟着转了”，
    那样质心位移就不能代表平台位移。
    max_match_mm 是平移对齐后最近邻的最大残差，用来判断 49 个点是否
    都正确配上了对。
    """
    idx, max_d = _match_nearest(base, cur)
    Q = base[idx]
    A = np.column_stack([Q, np.ones(len(Q))])
    coef, *_ = np.linalg.lstsq(A, cur, rcond=None)
    M = coef[:2, :].T                       # 2x2
    pred = A @ coef
    rms = float(np.sqrt(np.mean(np.sum((pred - cur) ** 2, axis=1))))
    rot = math.degrees(math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))
    scale = float(math.sqrt(abs(float(np.linalg.det(M)))))
    return rot, scale, rms, max_d


def _solve_displacement(d2: np.ndarray, d3: np.ndarray,
                        R32: np.ndarray) -> tuple[np.ndarray, float]:
    """
    已知 d2 = Δ2[:2]（相机2 观测量）、d3 = Δ3[:2]（相机3 观测量）、
    Δ3 = R32 @ Δ2，解三维 Δ2。

        行: [1 0 0; 0 1 0; R32[0]; R32[1]]
    4 个方程 3 个未知数 -> 最小二乘。
    """
    A = np.vstack([np.eye(3)[:2], R32[:2, :]])
    b = np.concatenate([np.asarray(d2, float), np.asarray(d3, float)])
    rank = int(np.linalg.matrix_rank(A))
    if rank < 3:
        raise ValueError(
            f"立体约束矩阵秩={rank}<3：两台相机的相对旋转退化为绕光轴旋转，"
            "无法观测深度")
    D, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = float(np.linalg.norm(A @ D - b))
    return D, res


def _fit_line(steps: np.ndarray, points: np.ndarray):
    """points_k ≈ p0 + k*v；返回 (p0, v, rms_mm)。"""
    A = np.column_stack([np.ones(len(steps)), steps])
    coef, *_ = np.linalg.lstsq(A, points, rcond=None)
    pred = A @ coef
    rms = float(np.sqrt(np.mean(np.sum((points - pred) ** 2, axis=1))))
    return coef[0], coef[1], rms


def process_group(axis: str, group_dir: Path,
                  cfg: WorldCalibConfig,
                  cam_ll: CameraModel, cam_lr: CameraModel,
                  board: core.BoardSpec, opts: core.CalibOptions,
                  R32: np.ndarray, log) -> GroupResult:
    pairs = pair_step_images(group_dir, cfg)
    if len(pairs) < 2:
        raise ValueError(f"{group_dir} 只有 {len(pairs)} 个位置，至少要 2 个")

    raw: list[tuple[int, Path, Path, np.ndarray, np.ndarray, Path, Path]] = []
    skipped: list[str] = []
    pitch = cfg.pitch_mm

    for step, ll_path, lr_path in pairs:
        try:
            uv_ll, src_ll = detect_with_fallback(ll_path, board, opts, cfg)
            uv_lr, src_lr = detect_with_fallback(lr_path, board, opts, cfg)
        except Exception as exc:
            skipped.append(f"step {step}: {exc}")
            if cfg.verbose:
                log(f"    [跳过] step {step}: {exc}")
            continue
        raw.append((step, ll_path, lr_path,
                    to_cam_mm(cam_ll, uv_ll), to_cam_mm(cam_lr, uv_lr),
                    src_ll, src_lr, uv_ll, uv_lr))

    if len(raw) < 2:
        raise ValueError(f"{group_dir} 有效位置不足 2 个（已跳过 "
                         f"{len(skipped)} 个）")

    raw.sort(key=lambda r: r[0])
    steps_all = [r[0] for r in raw]
    if len(set(steps_all)) != len(steps_all):
        raise ValueError(f"{group_dir} 步号重复: {steps_all}")

    base2 = raw[0][3]
    base3 = raw[0][4]
    c2_0 = base2.mean(axis=0)
    c3_0 = base3.mean(axis=0)

    observations: list[StepObservation] = []
    for step, ll_path, lr_path, mm2, mm3, src_ll, src_lr, uv_ll, uv_lr in raw:
        try:
            c2 = mm2.mean(axis=0)
            c3 = mm3.mean(axis=0)
            d2 = c2 - c2_0
            d3 = c3 - c3_0
            D, res = _solve_displacement(d2, d3, R32)
            r2, s2, _rms2, md2 = _affine_check(base2, mm2)
            r3, s3, _rms3, md3 = _affine_check(base3, mm3)
        except Exception as exc:
            skipped.append(f"step {step}: {exc}")
            if cfg.verbose:
                log(f"    [跳过] step {step}: {exc}")
            continue

        max_match = max(md2, md3)
        if max_match > cfg.match_max_frac_pitch * pitch:
            skipped.append(
                f"step {step}: 平移对齐后最近邻残差 {max_match:.4f}mm 超过"
                f"点距的 {cfg.match_max_frac_pitch:.0%}，49 点可能没有对齐")
            if cfg.verbose:
                log(f"    [跳过] step {step}: 匹配残差 {max_match:.4f}mm 过大")
            continue

        norm_disp = float(np.linalg.norm(D))
        ratio = res / norm_disp if norm_disp > 1e-12 else 0.0
        if ratio > cfg.stereo_hard:
            skipped.append(
                f"step {step}: 立体一致残差 {res:.5f}mm 占位移 "
                f"{ratio:.1%} > {cfg.stereo_hard:.0%}")
            if cfg.verbose:
                log(f"    [跳过] step {step}: 立体残差占比 {ratio:.1%}")
            continue

        observations.append(StepObservation(
            step=int(step),
            ll_name=ll_path.name, lr_name=lr_path.name,
            ll_source=str(src_ll), lr_source=str(src_lr),
            c2=c2, c3=c3, d2=d2, d3=d3, D=D,
            stereo_residual_mm=res,
            rot2_deg=r2, rot3_deg=r3, scale2=s2, scale3=s3,
            match_max_mm=max_match,
            n_ll=len(mm2), n_lr=len(mm3),
            uv2=np.asarray(uv_ll, dtype=np.float64),
            uv3=np.asarray(uv_lr, dtype=np.float64)))

        if cfg.verbose:
            log(f"    step {step:>3}: 本张位移 |D|={norm_disp:.6f}mm "
                f"立体残差={res:.6f}mm ({ratio:.2%}) "
                f"转角={r2:+.3f}/{r3:+.3f}deg "
                f"尺度={s2:.5f}/{s3:.5f}")

    if len(observations) < 2:
        raise ValueError(f"{group_dir} 有效位置不足 2 个（已跳过 "
                         f"{len(skipped)} 个）")

    # 文件名序号 = 拍摄序号；电机位置 = 拍摄序号 * 每张之间的步数。
    # 用电机位置做自变量拟合，斜率 v 直接就是 mm / 电机步。
    captures = np.array([o.step for o in observations], dtype=np.float64)
    motor_positions = captures * float(cfg.motor_steps_per_capture)
    Ds = np.array([o.D for o in observations])
    _p0, v, line_rms = _fit_line(motor_positions, Ds)
    step_mm = float(np.linalg.norm(v))          # mm / motor step
    if step_mm < 1e-12:
        raise ValueError(f"{group_dir} 拟合出的步长接近 0")

    return GroupResult(
        axis=axis,
        group=group_dir.name,
        steps=observations,
        v=v,
        step_mm=step_mm,
        direction=v / step_mm,
        line_rms_mm=line_rms,
        rotation_max_deg=float(max(
            max(abs(o.rot2_deg), abs(o.rot3_deg)) for o in observations)),
        scale_drift_max=float(max(
            max(abs(o.scale2 - 1.0), abs(o.scale3 - 1.0))
            for o in observations)),
        skipped=skipped,
    )


def combine_axis(axis: str, groups: list[GroupResult]) -> AxisResult:
    if not groups:
        raise ValueError(f"轴 {axis} 没有有效 group")

    V = np.array([g.v for g in groups])
    v_mean = V.mean(axis=0)
    step_mm = float(np.linalg.norm(v_mean))
    if step_mm < 1e-12:
        raise ValueError(f"轴 {axis} 的平均步长接近 0")
    direction = v_mean / step_mm

    dir_dev = []
    for g in groups:
        c = float(np.clip(g.direction @ direction, -1.0, 1.0))
        dir_dev.append(math.degrees(math.acos(c)))
    direction_scatter = float(np.sqrt(np.mean(np.square(dir_dev))))

    step_lengths = np.array([g.step_mm for g in groups])
    step_std = float(step_lengths.std(ddof=1)) if len(groups) > 1 else 0.0

    line_rms = float(np.sqrt(np.mean(
        np.square([g.line_rms_mm for g in groups]))))
    rot_max = max(g.rotation_max_deg for g in groups)

    return AxisResult(
        axis=axis, groups=groups, v_mean=v_mean, direction=direction,
        step_mm=step_mm, direction_scatter_deg=direction_scatter,
        step_mm_std=step_std, line_rms_mm=line_rms,
        rotation_max_deg=float(rot_max),
    )


def process_axis(axis: str, axis_dir: str, cfg: WorldCalibConfig,
                 cam_ll: CameraModel, cam_lr: CameraModel,
                 board: core.BoardSpec, opts: core.CalibOptions,
                 R32: np.ndarray, log) -> AxisResult:
    log("")
    log("=" * 72)
    log(f"轴 {axis}: {axis_dir}")
    log("=" * 72)

    groups_dirs = find_groups(Path(axis_dir))
    if len(groups_dirs) != cfg.groups_per_axis:
        log(f"  [提示] 实际 group 数 {len(groups_dirs)}，"
            f"配置期望 {cfg.groups_per_axis}")

    groups: list[GroupResult] = []
    for gdir in groups_dirs:
        log(f"  group {gdir.name}:")
        try:
            g = process_group(axis, gdir, cfg, cam_ll, cam_lr,
                              board, opts, R32, log)
        except Exception as exc:
            log(f"    [错误] 该组失败: {exc}")
            continue

        groups.append(g)
        log(f"    方向 = {_fmt(g.direction)}, "
            f"step={g.step_mm:.6f} mm/电机步, "
            f"直线 RMS={g.line_rms_mm:.5f} mm, "
            f"转角 max={g.rotation_max_deg:.3f} deg, "
            f"尺度漂移 max={g.scale_drift_max:.5f}")
        if g.skipped:
            log(f"    跳过 {len(g.skipped)} 个位置")

    if not groups:
        raise ValueError(f"轴 {axis} 的所有 group 都失败")

    result = combine_axis(axis, groups)
    log(f"  合并: 方向 = {_fmt(result.direction)}, "
        f"step={result.step_mm:.6f} ± {result.step_mm_std:.6f} mm/电机步, "
        f"方向离散={result.direction_scatter_deg:.3f} deg")
    return result


# ============================================================================
# 5. 参考点 / 世界原点
# ============================================================================

def _find_group(axis_res: AxisResult, name: str, log) -> GroupResult:
    if name:
        g = next((g for g in axis_res.groups if g.group == name), None)
        if g is None:
            log(f"  [警告] 找不到参考组 {name}，改用第一组")
            g = axis_res.groups[0]
        return g
    return axis_res.groups[0]


def _find_step(group: GroupResult, step: Optional[int], log):
    if step is not None:
        s = next((s for s in group.steps if s.step == step), None)
        if s is not None:
            return s
        log(f"  [警告] 参考组 {group.group} 里没有 step {step}，"
            f"改用 step {group.steps[0].step}")
    return group.steps[0]


def _board_tilt_deg(image_path: Path, cam: CameraModel,
                    board: core.BoardSpec, opts: core.CalibOptions
                    ) -> Optional[float]:
    """
    标定板与相机光轴夹角（度），纯诊断用。

    |det(A^-1 M)| = |cos(tilt)|，M 是板毫米 -> 像素的仿射线性部分，
    A = [[alpha,gamma],[0,beta]]。该量与点排序的 90°/镜像歧义无关，
    所以即使三角形识别错也能算对。
    """
    try:
        gray = core.read_gray(image_path)
        centers, _binary, _info, _score = core.detect_dots(gray, board, opts)
        ordered, obj, _rms, _k, _cw = core.order_board_points(
            centers, board, None, override=0)
        H, _ = core.fit_homography(np.asarray(obj, float),
                                   np.asarray(ordered, float))
        ratio = abs(float(np.linalg.det(H[:2, :2]))) / (cam.alpha * cam.beta)
        return math.degrees(math.acos(float(np.clip(ratio, -1.0, 1.0))))
    except Exception:
        return None


def select_reference(axis_results: dict[str, AxisResult],
                     cfg: WorldCalibConfig,
                     cam_ll: CameraModel, cam_lr: CameraModel,
                     board: core.BoardSpec, opts: core.CalibOptions,
                     calib: dict, log) -> dict:
    """
    选参考组/参考步，返回原点 O 与立体平移 t_rel。

    O = (质心_X, 质心_Y, origin_depth_mm)   在相机2 坐标系里
    t_rel 由 O 与相机3 的质心反推，保证参考点的四平面反算恰好得到 O。
    """
    axis = cfg.reference_axis
    if axis not in axis_results:
        raise ValueError(f"参考轴 {axis} 不存在")

    group = _find_group(axis_results[axis], cfg.reference_group, log)
    obs = _find_step(group, cfg.reference_step, log)

    O = np.array([obs.c2[0], obs.c2[1], float(cfg.origin_depth_mm)])
    P3_ref = np.array([obs.c3[0], obs.c3[1], 0.0])

    R32 = np.asarray(calib["stereo"]["R_c2_to_c3"], dtype=np.float64)
    # 让参考点的四平面反算恰好回到 O（P3 的深度同样按规范取 0）
    t_rel = P3_ref - R32 @ O

    # 自检：用 t_rel 反算参考点，应恰好回到 O
    A = np.vstack([np.eye(3)[:2], R32[:2, :]])
    b = np.concatenate([obs.c2, obs.c3 - t_rel[:2]])
    P_recon, *_ = np.linalg.lstsq(A, b, rcond=None)
    self_check = float(np.linalg.norm(P_recon - O))

    tilt_ll = _board_tilt_deg(Path(obs.ll_source), cam_ll, board, opts)
    tilt_lr = _board_tilt_deg(Path(obs.lr_source), cam_lr, board, opts)
    tilt_cal_ll = calib.get("cameras", {}).get(cfg.ll_key, {}).get(
        "board_tilt_deg")
    tilt_cal_lr = calib.get("cameras", {}).get(cfg.lr_key, {}).get(
        "board_tilt_deg")

    ref = {
        "camera_frame": "camera2",
        "axis": axis,
        "group": group.group,
        "step": int(obs.step),
        "motor_position": int(obs.step) * int(cfg.motor_steps_per_capture),
        "ll_image": obs.ll_source,
        "lr_image": obs.lr_source,
        "definition": "7x7 点阵质心；奇数网格的质心正好落在中心圆点上",
        "centroid_camera2_mm": obs.c2.tolist(),
        "centroid_camera3_mm": obs.c3.tolist(),
        "origin_camera2_mm": O.tolist(),
        "origin_depth_gauge_mm": float(cfg.origin_depth_mm),
        "origin_note": (
            "远心相机看不到沿光轴的平移；原点在相机2 光轴方向的位置是"
            "不可观测量，按与 calibration_result.json 中 tz=0 相同的约定取 "
            "origin_depth_gauge_mm"),
        "stereo_translation_c2_to_c3_mm": t_rel.tolist(),
        "self_check_reconstruction_error_mm": self_check,
        "board_tilt_deg_captures": {"ll": tilt_ll, "lr": tilt_lr},
        "board_tilt_deg_calibration": {"ll": tilt_cal_ll, "lr": tilt_cal_lr},
    }

    log("")
    log("=" * 72)
    log("参考点（世界坐标原点）")
    log("=" * 72)
    log(f"  取自 {axis}/{group.group}/step {obs.step}，"
        f"用 49 点质心（= 中心圆点）")
    log(f"  相机2 质心 = {_fmt(obs.c2)} mm")
    log(f"  相机3 质心 = {_fmt(obs.c3)} mm")
    log(f"  原点 O(相机2系) = {_fmt(O)} mm")
    log(f"  反算自检误差 = {self_check:.3e} mm")
    if None not in (tilt_ll, tilt_lr, tilt_cal_ll, tilt_cal_lr):
        log(f"  板倾角: 本次 {tilt_ll:.2f}/{tilt_lr:.2f} deg，"
            f"相机标定时 {tilt_cal_ll:.2f}/{tilt_cal_lr:.2f} deg")
    return ref


# ============================================================================
# 6. 世界系构造
# ============================================================================

def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
                      -1.0, 1.0))
    return math.degrees(math.acos(c))


def build_frame(axis_results: dict[str, AxisResult],
                origin: np.ndarray,
                cfg: WorldCalibConfig, log) -> dict:
    """由三轴方向和原点构造世界系（坐标系 = 相机2 的相机坐标系）。"""
    signs = dict(zip("xyz", cfg.axis_signs))
    u = {a: axis_results[a].direction * float(signs[a]) for a in "xyz"}
    M = np.column_stack([u["x"], u["y"], u["z"]])   # 列 = 世界轴在相机2系

    det_raw = float(np.linalg.det(M))
    if abs(det_raw) < 1e-9:
        raise ValueError("三轴方向接近共面，无法构造世界坐标系")

    U, _S, Vt = np.linalg.svd(M)
    R = U @ Vt
    sign_flipped = False
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
        sign_flipped = True

    corr = {a: _angle_between(u[a], R[:, i]) for i, a in enumerate("xyz")}
    nonorth = {}
    for i, a in enumerate("xyz"):
        for j, b in enumerate("xyz"):
            if j <= i:
                continue
            nonorth[f"{a}{b}"] = abs(_angle_between(u[a], u[b]) - 90.0)

    W_raw = np.linalg.inv(M)
    W_orth = R.T
    O = np.asarray(origin, dtype=np.float64)

    T_raw = np.eye(4)
    T_raw[:3, :3] = W_raw
    T_raw[:3, 3] = -W_raw @ O
    T_orth = np.eye(4)
    T_orth[:3, :3] = W_orth
    T_orth[:3, 3] = -W_orth @ O

    log("")
    log("=" * 72)
    log("世界坐标系（相机2 相机坐标系）")
    log("=" * 72)
    log(f"  原点 O = {_fmt(O)} mm")
    log("  原始轴（列向量，相机2系）:")
    for i, a in enumerate("xyz"):
        log(f"    {a} = {_fmt(u[a])}  ({axis_results[a].step_mm:.6f} mm/电机步)")
    log("  轴间不正交: "
        + ", ".join(f"{k}={v:.4f} deg" for k, v in nonorth.items()))
    log(f"  det(原始轴) = {det_raw:+.6f}"
        + ("  [警告] 左手系/轴符号需检查" if det_raw < 0 else ""))
    log("  正交化轴（列向量，相机2系）:")
    for i, a in enumerate("xyz"):
        log(f"    {a} = {_fmt(R[:, i])}  (修正 {corr[a]:.4f} deg)")
    log(f"  正交化后 det = {np.linalg.det(R):+.6f}"
        + ("  [提示] 已翻转一个轴以保持右手系"
           if sign_flipped else ""))

    return {
        "frame_id": "camera2",
        "origin_camera_mm": O.tolist(),
        "raw_axes_camera": {a: u[a].tolist() for a in "xyz"},
        "camera_from_world_raw": M.tolist(),          # 列 = 世界轴
        "world_from_camera_raw": W_raw.tolist(),
        "non_orthogonality_deg": nonorth,
        "det_raw": det_raw,
        "orthonormal_axes_camera": {a: R[:, i].tolist()
                                    for i, a in enumerate("xyz")},
        "camera_from_world_orthonormal": R.tolist(),  # 列 = 世界轴
        "world_from_camera_orthonormal": W_orth.tolist(),
        "orthonormalization_correction_deg": corr,
        "det_orthonormal": float(np.linalg.det(R)),
        "sign_flipped_for_right_handed": sign_flipped,
        "world_from_camera_4x4_raw": T_raw.tolist(),
        "world_from_camera_4x4_orthonormal": T_orth.tolist(),
        "matrix_layout": "3x3 矩阵行优先；camera_from_world_* 的列是"
                         "世界 x/y/z 轴在相机2 相机坐标系中的方向。"
                         "P_world = world_from_camera @ (P_camera2 - origin)",
    }


# ============================================================================
# 6.5 用已知电机步相对位移做 LM 精化
# ============================================================================

LM_SIGMA_DATA_MM = 0.0005       # 每步测量噪声（mm）
LM_SIGMA_LOG_SCALE = 0.01       # 相机 alpha/beta 的相对先验（1%，尺度半开放）
LM_SIGMA_GAMMA = 0.1            # gamma 先验（px/mm）
LM_SIGMA_K1 = 1e-8              # k1 先验（像素单位）
LM_SIGMA_K2 = 1e-14             # k2 先验（像素单位）
LM_SIGMA_UV0 = 0.5              # u0/v0 先验（px）
LM_SIGMA_R32_DEG = 0.02         # R32 修正角的先验（0.02°）
LM_SIGMA_AXIS_REL = 0.005       # 轴向量每个分量的相对先验（0.5%）


def _rotvec_to_matrix(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _uv_centroid_mm(uv: np.ndarray, cam) -> np.ndarray:
    """49 个像素点 -> 相机 mm 质心（与 to_cam_mm 后取均值完全一致）。"""
    uv = np.asarray(uv, dtype=np.float64)
    out = np.empty((len(uv), 2), dtype=np.float64)
    for i, (u, v) in enumerate(uv):
        out[i, 0], out[i, 1] = cam.pixel_to_cam_xy(float(u), float(v))
    return out.mean(axis=0)


def _groups_for_lm(axis_results):
    out = []
    for a in "xyz":
        for g in axis_results[a].groups:
            out.append((a, g))
    return out


def _camera_from_params(p, cam0, off):
    """每个相机 7 个参数：log(alpha), log(beta), dgamma, dk1, dk2, du0, dv0。"""
    return replace(
        cam0,
        alpha=cam0.alpha * math.exp(p[off + 0]),
        beta=cam0.beta * math.exp(p[off + 1]),
        gamma=cam0.gamma + p[off + 2],
        k1=cam0.k1 + p[off + 3],
        k2=cam0.k2 + p[off + 4],
        u0=cam0.u0 + p[off + 5],
        v0=cam0.v0 + p[off + 6],
    )


def _unpack_lm(p, cam_ll0, cam_lr0, R32_0, v0):
    cam_ll = _camera_from_params(p, cam_ll0, 0)
    cam_lr = _camera_from_params(p, cam_lr0, 7)
    R32 = _rotvec_to_matrix(p[14:17]) @ R32_0
    axes = {a: v0[a] + p[17 + 3 * i:20 + 3 * i]
            for i, a in enumerate("xyz")}
    return cam_ll, cam_lr, R32, axes


def _lm_residuals(p, groups, cam_ll0, cam_lr0, R32_0, v0,
                  cfg, motor_steps):
    """参数：两台相机各 7 个内参 + R32 修正(3) + 三轴 v(9)，共 26 个。"""
    cam_ll, cam_lr, R32, axes = _unpack_lm(
        p, cam_ll0, cam_lr0, R32_0, v0)

    res = []
    T = _step_matrix(axes)
    sigma_steps = np.array([
        LM_SIGMA_DATA_MM / float(np.linalg.norm(v0[a])) for a in "xyz"])
    ax_idx = {"x": 0, "y": 1, "z": 2}
    for axis, g in groups:
        obs = g.steps
        if len(obs) < 2:
            continue
        Ds = _d_relative_to_first(obs, cam_ll, cam_lr, R32)
        # 目标：本组对应轴走 Δ 步，其余两轴 0 步
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                d = Ds[j] - Ds[i]
                dm = (obs[j].step - obs[i].step) * motor_steps
                s_meas = np.linalg.solve(T, d)
                s_known = np.zeros(3)
                s_known[ax_idx[axis]] = dm
                res.extend((s_meas - s_known) / sigma_steps)

    # 先验：尺度只做弱约束，允许相机参数与轴向量一起调整
    pri = []
    for off in (0, 7):
        pri.extend([
            p[off + 0] / LM_SIGMA_LOG_SCALE,
            p[off + 1] / LM_SIGMA_LOG_SCALE,
            p[off + 2] / LM_SIGMA_GAMMA,
            p[off + 3] / LM_SIGMA_K1,
            p[off + 4] / LM_SIGMA_K2,
            p[off + 5] / LM_SIGMA_UV0,
            p[off + 6] / LM_SIGMA_UV0,
        ])
    pri.extend(p[14:17] / math.radians(LM_SIGMA_R32_DEG))
    for a in "xyz":
        scale = LM_SIGMA_AXIS_REL * float(np.linalg.norm(v0[a]))
        pri.extend((axes[a] - v0[a]) / scale)
    res.extend(pri)
    return np.asarray(res, dtype=np.float64)


def _step_matrix(axes):
    """列 = 世界 x/y/z 每电机步在相机2系中的位移（mm/步）。"""
    return np.column_stack([axes["x"], axes["y"], axes["z"]])


def _d_relative_to_first(obs, cam_ll, cam_lr, R32):
    c20 = _uv_centroid_mm(obs[0].uv2, cam_ll)
    c30 = _uv_centroid_mm(obs[0].uv3, cam_lr)
    out = []
    for o in obs:
        c2 = _uv_centroid_mm(o.uv2, cam_ll)
        c3 = _uv_centroid_mm(o.uv3, cam_lr)
        D, _ = _solve_displacement(c2 - c20, c3 - c30, R32)
        out.append(D)
    return np.array(out)


def _pair_rows(groups, cam_ll, cam_lr, R32, axes, motor_steps):
    rows = []
    T = _step_matrix(axes)
    ax_idx = {"x": 0, "y": 1, "z": 2}
    for axis, g in groups:
        obs = g.steps
        if len(obs) < 2:
            continue
        Ds = _d_relative_to_first(obs, cam_ll, cam_lr, R32)
        v = axes[axis]
        vv = float(v @ v)
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                d = Ds[j] - Ds[i]
                dm = (obs[j].step - obs[i].step) * motor_steps
                pred = dm * v
                e = d - pred
                along = float(e @ v / vv) if vv > 1e-20 else 0.0
                cross = float(np.linalg.norm(e - along * v))
                s_meas = np.linalg.solve(T, d)
                s_known = np.zeros(3)
                s_known[ax_idx[axis]] = dm
                rows.append({
                    "axis": axis, "group": g.group,
                    "i": int(obs[i].step), "j": int(obs[j].step),
                    "delta_motor_steps": int(dm),
                    "d": d, "err": e,
                    "err_mm": float(np.linalg.norm(e)),
                    "err_along_steps": along,
                    "err_cross_mm": cross,
                    "s_known": s_known, "s_meas": s_meas,
                    "err_steps": s_meas - s_known,
                })
    return rows


def _pair_summary(rows):
    out = {}
    for r in rows:
        key = (r["axis"], r["group"])
        out.setdefault(key, []).append(r)
    summary = []
    for (axis, group), rs in sorted(out.items()):
        e = np.array([r["err_mm"] for r in rs])
        a = np.array([abs(r["err_along_steps"]) for r in rs])
        c = np.array([r["err_cross_mm"] for r in rs])
        es = np.array([r["err_steps"] for r in rs])
        summary.append({
            "axis": axis, "group": group, "n_pairs": len(rs),
            "rms_mm": float(np.sqrt(np.mean(e ** 2))),
            "max_mm": float(e.max()),
            "rms_along_steps": float(np.sqrt(np.mean(a ** 2))),
            "max_along_steps": float(a.max()),
            "rms_cross_mm": float(np.sqrt(np.mean(c ** 2))),
            "max_cross_mm": float(c.max()),
            "step_rms": np.sqrt(np.mean(es ** 2, axis=0)).tolist(),
            "step_max": np.max(np.abs(es), axis=0).tolist(),
            "step_norm_rms": float(np.sqrt(np.mean(
                np.sum(es ** 2, axis=1)))),
            "step_norm_max": float(np.max(np.linalg.norm(es, axis=1))),
        })
    return summary


def refine_world_lm(axis_results, cam_ll, cam_lr, R32, cfg, log):
    """以已知电机步相对位移为目标，用 LM 精化相机尺度、R32 和三轴向量。"""
    groups = _groups_for_lm(axis_results)
    v0 = {a: np.asarray(axis_results[a].v_mean, dtype=np.float64)
          for a in "xyz"}
    motor_steps = float(cfg.motor_steps_per_capture)

    log("")
    log("=" * 72)
    log("LM 精化：以已知电机步相对位移为目标")
    log("=" * 72)
    log(f"  数据: {len(groups)} 个 group，"
        f"{sum(max(0, len(g.steps) - 1) for _, g in groups)} 个相对位移点")
    log("  尺度: 开放（alpha_LL 不再固定，只加 1% 弱先验）")
    log("  待优化: 两台相机各 7 个内参 + R32(3) + 三轴 v(9)，共 26 个")

    before_rows = _pair_rows(groups, cam_ll, cam_lr, R32, v0, motor_steps)
    before = _pair_summary(before_rows)

    x0 = np.zeros(26, dtype=np.float64)
    sol = least_squares(
        _lm_residuals, x0, method="lm", x_scale="jac",
        max_nfev=4000, ftol=1e-12, xtol=1e-12, gtol=1e-12,
        args=(groups, cam_ll, cam_lr, R32, v0, cfg, motor_steps))

    p = sol.x
    cam_ll_new, cam_lr_new, R32_new, axes_new = _unpack_lm(
        p, cam_ll, cam_lr, R32, v0)

    try:
        sv = np.linalg.svd(sol.jac, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-300 else float("inf")
    except Exception:
        cond = float("nan")

    after_rows = _pair_rows(groups, cam_ll_new, cam_lr_new, R32_new,
                            axes_new, motor_steps)
    after = _pair_summary(after_rows)

    def step_rms(c2, c3, R, axes):
        T = _step_matrix(axes)
        vals = []
        ax_idx = {"x": 0, "y": 1, "z": 2}
        for axis, g in groups:
            obs = g.steps
            if len(obs) < 2:
                continue
            Ds = _d_relative_to_first(obs, c2, c3, R)
            for i in range(len(obs)):
                for j in range(i + 1, len(obs)):
                    dm = (obs[j].step - obs[i].step) * motor_steps
                    s_meas = np.linalg.solve(T, Ds[j] - Ds[i])
                    s_known = np.zeros(3)
                    s_known[ax_idx[axis]] = dm
                    vals.append(s_meas - s_known)
        es = np.asarray(vals)
        return (np.sqrt(np.mean(es ** 2, axis=0)),
                float(np.sqrt(np.mean(np.sum(es ** 2, axis=1)))))

    rms_before, norm_before = step_rms(cam_ll, cam_lr, R32, v0)
    rms_after, norm_after = step_rms(cam_ll_new, cam_lr_new,
                                     R32_new, axes_new)

    # 参数变化
    def dir_change_deg(a, b):
        c = float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
                          -1.0, 1.0))
        return math.degrees(math.acos(c))

    def cam_changes(p, off, cam0):
        return {
            "alpha_rel_pct": (math.exp(p[off + 0]) - 1.0) * 100.0,
            "beta_rel_pct": (math.exp(p[off + 1]) - 1.0) * 100.0,
            "gamma_delta": float(p[off + 2]),
            "k1_delta": float(p[off + 3]),
            "k2_delta": float(p[off + 4]),
            "u0_delta": float(p[off + 5]),
            "v0_delta": float(p[off + 6]),
        }

    changes = {
        "cameras": {
            "ll": cam_changes(p, 0, cam_ll),
            "lr": cam_changes(p, 7, cam_lr),
        },
        "R32_correction_deg": math.degrees(float(np.linalg.norm(p[14:17]))),
        "axes": {
            a: {
                "step_mm_before": float(np.linalg.norm(v0[a])),
                "step_mm_after": float(np.linalg.norm(axes_new[a])),
                "step_mm_rel_pct": (
                    float(np.linalg.norm(axes_new[a]) /
                          np.linalg.norm(v0[a]) - 1.0) * 100.0),
                "direction_change_deg": dir_change_deg(v0[a], axes_new[a]),
            }
            for a in "xyz"
        },
    }

    def _fmt3(v):
        return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"

    log(f"  各轴步数误差 RMS: {_fmt3(rms_before)} -> "
        f"{_fmt3(rms_after)} 步")
    log(f"  合成步数误差 RMS: {norm_before:.2f} -> {norm_after:.2f} 步")
    log(f"  Jacobian 条件数: {cond:.3e}（尺度/失真方向弱可观测）")
    for key in ("ll", "lr"):
        c = changes["cameras"][key]
        log(f"  {key.upper()}: alpha {c['alpha_rel_pct']:+.3f}%, "
            f"beta {c['beta_rel_pct']:+.3f}%, "
            f"gamma {c['gamma_delta']:+.4f}, "
            f"u0 {c['u0_delta']:+.3f}, v0 {c['v0_delta']:+.3f}")
    log(f"  R32 修正: {changes['R32_correction_deg']:.5f} deg")
    for a in "xyz":
        c = changes["axes"][a]
        log(f"    {a}: step {c['step_mm_before']:.7f} -> "
            f"{c['step_mm_after']:.7f} mm/step "
            f"({c['step_mm_rel_pct']:+.3f}%), "
            f"方向变化 {c['direction_change_deg']:.4f} deg")

    return {
        "groups": groups,
        "cam_ll": cam_ll_new, "cam_lr": cam_lr_new,
        "R32": R32_new, "axes": axes_new,
        "step_rms_before": rms_before.tolist(),
        "step_rms_after": rms_after.tolist(),
        "step_norm_before": norm_before, "step_norm_after": norm_after,
        "before_summary": before, "after_summary": after,
        "before_rows": before_rows, "after_rows": after_rows,
        "changes": changes,
        "p": p.tolist(),
        "jacobian_condition_number": cond,
    }


def write_lm_outputs(refine, axis_results, cfg, out_dir: Path,
                     origin: np.ndarray) -> tuple[Path, Path, Path]:
    """把精化后的参数、相对位移表和报告写到文件。"""
    d = refine
    cam_ll, cam_lr = d["cam_ll"], d["cam_lr"]
    axes_new = d["axes"]

    new_axis_results = {}
    for a in "xyz":
        v = axes_new[a]
        L = float(np.linalg.norm(v))
        new_axis_results[a] = replace(
            axis_results[a], v_mean=v, direction=v / L, step_mm=L)
    frame = build_frame(new_axis_results, origin, cfg,
                        lambda *args, **kwargs: None)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "world_calibration_result_lm.json"
    csv_path = out_dir / "relative_displacements_lm.csv"
    txt_path = out_dir / "lm_refinement_report.txt"

    cam_json = {}
    for key, cam, role in ((cfg.ll_key, cam_ll, "LL"),
                           (cfg.lr_key, cam_lr, "LR")):
        cam_json[key] = {
            "role": role,
            "alpha_px_per_mm": float(cam.alpha),
            "beta_px_per_mm": float(cam.beta),
            "gamma_px_per_mm": float(cam.gamma),
            "k1_pixel": float(cam.k1),
            "k2_pixel": float(cam.k2),
            "u0": float(cam.u0),
            "v0": float(cam.v0),
        }

    payload = {
        "format_version": 2,
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": "世界系标定参数的 LM 精化结果（目标 = 已知电机步相对位移）",
        "method": "levenberg_marquardt_relative_step_targets",
        "objective": (
            "对每个 group 的每一对位姿，把双目质心位移解出的三维位移差 "
            "与“相对电机步数 × 该轴 mm/步”的差作为残差；相机内参、R32 "
            "和三轴向量一起优化。"),
        "scale_note": (
            "绝对尺度本身不可观测（相机焦距与轴向量可同时缩放而不改变残差）；"
            "这里用 1% 弱先验把尺度约束在相机标定值附近，允许数据小幅调整。"),
        "optimized_parameters": {
            "cameras": "alpha, beta, gamma, k1, k2, u0, v0（两台各 7 个）",
            "stereo": "R32 修正旋转向量（3）",
            "axes": "三轴向量（9）",
        },
        "cameras": cam_json,
        "stereo": {
            "R_c2_to_c3": d["R32"].tolist(),
            "correction_deg": d["changes"]["R32_correction_deg"],
        },
        "axes": {
            a: {
                "direction_camera": (
                    axes_new[a] / np.linalg.norm(axes_new[a])).tolist(),
                "step_mm_per_step": float(np.linalg.norm(axes_new[a])),
                "step_mm_per_capture": float(
                    np.linalg.norm(axes_new[a]) * cfg.motor_steps_per_capture),
                "step_mm_rel_pct": d["changes"]["axes"][a]["step_mm_rel_pct"],
                "direction_change_deg":
                    d["changes"]["axes"][a]["direction_change_deg"],
            }
            for a in "xyz"
        },
        "frame": frame,
        "lm": {
            "data_sigma_mm": LM_SIGMA_DATA_MM,
            "prior_sigma_log_scale": LM_SIGMA_LOG_SCALE,
            "prior_sigma_gamma": LM_SIGMA_GAMMA,
            "prior_sigma_k1": LM_SIGMA_K1,
            "prior_sigma_k2": LM_SIGMA_K2,
            "prior_sigma_uv0": LM_SIGMA_UV0,
            "prior_sigma_r32_deg": LM_SIGMA_R32_DEG,
            "prior_sigma_axis_rel": LM_SIGMA_AXIS_REL,
            "step_rms_before": d["step_rms_before"],
            "step_rms_after": d["step_rms_after"],
            "step_norm_before": d["step_norm_before"],
            "step_norm_after": d["step_norm_after"],
            "jacobian_condition_number": d.get("jacobian_condition_number"),
            "parameter_changes": d["changes"],
            "pair_summary_before": d["before_summary"],
            "pair_summary_after": d["after_summary"],
        },
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        import csv as _csv
        w = _csv.writer(f)
        w.writerow([
            "axis", "group", "step_i", "step_j",
            "delta_motor_steps",
            "known_x_steps", "known_y_steps", "known_z_steps",
            "meas_x_steps", "meas_y_steps", "meas_z_steps",
            "err_x_steps", "err_y_steps", "err_z_steps",
            "dx_mm", "dy_mm", "dz_mm", "err_mm",
            "err_along_steps", "err_cross_mm",
        ])
        for r in d["after_rows"]:
            w.writerow([
                r["axis"], r["group"], r["i"], r["j"],
                r["delta_motor_steps"],
                *[f"{x:.4f}" for x in r["s_known"]],
                *[f"{x:.4f}" for x in r["s_meas"]],
                *[f"{x:.4f}" for x in r["err_steps"]],
                *[f"{x:.8f}" for x in r["d"]],
                f"{r['err_mm']:.8f}",
                f"{r['err_along_steps']:.4f}",
                f"{r['err_cross_mm']:.8f}",
            ])

    lines = [
        "世界系标定参数 LM 精化报告",
        "=" * 68,
        "目标: 已知电机步相对位移（每个 group 内不同拍摄序号之间）",
        "各轴步数误差 RMS: ("
        + ", ".join(f"{x:.2f}" for x in d["step_rms_before"])
        + ") -> ("
        + ", ".join(f"{x:.2f}" for x in d["step_rms_after"]) + ") 步",
        f"合成步数误差 RMS: {d['step_norm_before']:.2f} -> "
        f"{d['step_norm_after']:.2f} 步",
        f"Jacobian 条件数: {d.get('jacobian_condition_number', float('nan')):.3e}",
        "（尺度与相机焦距/轴向量可互换，绝对尺度本身不可观测）",
        "",
        "参数变化:",
    ]
    for key in ("ll", "lr"):
        c = d["changes"]["cameras"][key]
        lines.append(
            f"  {key.upper()}: alpha {c['alpha_rel_pct']:+.4f}%, "
            f"beta {c['beta_rel_pct']:+.4f}%, "
            f"gamma {c['gamma_delta']:+.5f} px/mm, "
            f"k1 {c['k1_delta']:+.3e}, k2 {c['k2_delta']:+.3e}, "
            f"u0 {c['u0_delta']:+.4f}, v0 {c['v0_delta']:+.4f}")
    lines.append(f"  R32 修正 : {d['changes']['R32_correction_deg']:.5f} deg")
    for a in "xyz":
        c = d["changes"]["axes"][a]
        lines.append(
            f"  {a}: step {c['step_mm_before']:.8f} -> "
            f"{c['step_mm_after']:.8f} mm/step "
            f"({c['step_mm_rel_pct']:+.4f}%), "
            f"方向 {c['direction_change_deg']:.5f} deg")
    lines += ["", "各 group 相对位移误差（精化前 -> 精化后）:"]
    b_by = {(s["axis"], s["group"]): s for s in d["before_summary"]}
    for s in d["after_summary"]:
        b = b_by.get((s["axis"], s["group"]))
        b_step = ("(" + ", ".join(f"{x:.2f}" for x in b["step_rms"]) + ")"
                  if b else "nan")
        s_step = "(" + ", ".join(f"{x:.2f}" for x in s["step_rms"]) + ")"
        lines.append(
            f"  {s['axis']}/{s['group']}: "
            f"步数 RMS {b_step} -> {s_step}, "
            f"合成 {b['step_norm_rms'] if b else float('nan'):.2f} -> "
            f"{s['step_norm_rms']:.2f} 步")
    lines += ["", f"逐对相对位移: {csv_path.name}"]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, txt_path



def _fmt(v, prec: int = 6) -> str:
    return "[" + ", ".join(f"{float(x):+.{prec}f}" for x in v) + "]"


def _quality(axis_results: dict[str, AxisResult],
             cfg: WorldCalibConfig, ref: dict, frame: dict
             ) -> tuple[dict, list[str]]:
    warnings: list[str] = []

    max_stereo = 0.0
    max_line = 0.0
    max_rot = 0.0
    n_skipped = 0
    n_steps = 0
    for res in axis_results.values():
        for g in res.groups:
            n_skipped += len(g.skipped)
            n_steps += len(g.steps)
            max_line = max(max_line, g.line_rms_mm)
            max_rot = max(max_rot, g.rotation_max_deg)
            for s in g.steps:
                norm = float(np.linalg.norm(s.D))
                ratio = s.stereo_residual_mm / norm if norm > 1e-12 else 0.0
                max_stereo = max(max_stereo, ratio)

    max_dir = max(r.direction_scatter_deg for r in axis_results.values())
    max_step_std = max(r.step_mm_std for r in axis_results.values())
    max_nonorth = max(frame["non_orthogonality_deg"].values()) \
        if frame["non_orthogonality_deg"] else 0.0
    max_corr = max(frame["orthonormalization_correction_deg"].values())

    if max_stereo > cfg.stereo_warn:
        warnings.append(
            f"最大立体一致残差占比={max_stereo:.2%} > {cfg.stereo_warn:.0%}；"
            "相机相对旋转 R32 与本次数据可能不一致")
    if max_line > cfg.line_rms_warn_mm:
        warnings.append(
            f"最大直线拟合 RMS={max_line:.5f}mm > {cfg.line_rms_warn_mm}mm")
    if max_rot > cfg.board_rotation_warn_deg:
        warnings.append(
            f"平台运动时标定板最大转角={max_rot:.3f}deg > "
            f"{cfg.board_rotation_warn_deg}deg，质心位移可能被转动污染")
    if max_dir > cfg.direction_scatter_warn_deg:
        warnings.append(
            f"各 group 轴方向离散={max_dir:.3f}deg > "
            f"{cfg.direction_scatter_warn_deg}deg")
    if max_step_std > cfg.step_mm_std_warn:
        warnings.append(
            f"各 group 步长标准差={max_step_std:.6f}mm > "
            f"{cfg.step_mm_std_warn}mm")
    if max_nonorth > cfg.nonorthogonality_warn_deg:
        warnings.append(
            f"三轴最大不正交={max_nonorth:.3f}deg > "
            f"{cfg.nonorthogonality_warn_deg}deg；"
            "原始轴和正交化轴会给出不同结果，注意选用哪一套")
    if n_skipped:
        warnings.append(f"共跳过 {n_skipped} 个位置，检查这些图是否模糊/"
                        "板不在视野内/点识别失败")
    if frame["det_raw"] < 0:
        warnings.append("原始轴 det < 0（左手系）：检查 axis_signs 或电机"
                        "正方向定义")

    tilt = ref.get("board_tilt_deg_captures", {})
    tilt_cal = ref.get("board_tilt_deg_calibration", {})
    for k, name in (("ll", cfg.ll_key), ("lr", cfg.lr_key)):
        a, b = tilt.get(k), tilt_cal.get(k)
        if a is not None and b is not None and abs(a - b) > cfg.board_tilt_warn_deg:
            warnings.append(
                f"标定板倾角与相机标定时不同：{k.upper()} 本次 {a:.2f}deg，"
                f"相机标定时 {b:.2f}deg。v2 已不依赖板位姿，此警告只是提醒"
                "‘标定板被重新装过’，旧版算法在这种情况下会失效")

    for axis, res in axis_results.items():
        n_groups = len(res.groups)
        max_steps = max((len(g.steps) for g in res.groups), default=0)
        if (n_groups < cfg.groups_per_axis
                or max_steps < cfg.steps_per_axis):
            warnings.append(
                f"轴 {axis} 只找到 {n_groups} 组，单组最多 {max_steps} 个"
                f"有效拍摄位置；配置期望 {cfg.groups_per_axis} 组/"
                f"{cfg.steps_per_axis} 个位置。重复性统计会偏弱")

    quality = {
        "n_groups": {a: len(r.groups) for a, r in axis_results.items()},
        "n_steps": n_steps,
        "max_stereo_residual_ratio": max_stereo,
        "max_line_rms_mm": max_line,
        "max_board_rotation_deg": max_rot,
        "max_direction_scatter_deg": max_dir,
        "max_step_mm_std": max_step_std,
        "max_nonorthogonality_deg": max_nonorth,
        "max_orthonormalization_correction_deg": max_corr,
        "n_skipped_positions": n_skipped,
        "warnings": warnings,
    }
    return quality, warnings


# ============================================================================
# 8. 主流程
# ============================================================================

def run(cfg: WorldCalibConfig, args) -> int:
    verbose = cfg.verbose

    def log(msg=""):
        if verbose:
            print(msg)

    if int(cfg.motor_steps_per_capture) <= 0:
        print("[错误] motor_steps_per_capture 必须为正整数（每张照片之间"
              "电机走的步数，当前默认 100）")
        return 2

    calib_path = Path(cfg.calib_json)
    if not calib_path.exists():
        print(f"[错误] 找不到相机标定结果: {calib_path}")
        return 2

    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    if "stereo" not in calib:
        print("[错误] 相机标定结果缺少 stereo 段：无法得到两相机的相对旋转")
        return 2
    if "R_c2_to_c3" not in calib["stereo"]:
        print("[错误] stereo 段缺少 R_c2_to_c3")
        return 2

    cameras = calib.get("cameras", {})
    for key in (cfg.ll_key, cfg.lr_key):
        if key not in cameras:
            print(f"[错误] 标定结果里没有相机 '{key}'，"
                  f"可用: {', '.join(cameras)}")
            return 2

    cam_ll = CameraModel.from_json(cfg.ll_key, cameras[cfg.ll_key])
    cam_lr = CameraModel.from_json(cfg.lr_key, cameras[cfg.lr_key])
    R32 = np.asarray(calib["stereo"]["R_c2_to_c3"], dtype=np.float64)

    board = core.BoardSpec(cfg.board_nx, cfg.board_ny, cfg.pitch_mm)
    opts = core.CalibOptions(
        board_nx=cfg.board_nx,
        board_ny=cfg.board_ny,
        pitch_mm=cfg.pitch_mm,
        z_shift_mm=0.0,
        pixel_size_mm=0.00375,
        dot_min_circularity=0.55,
        # 两台相机夹角很大，标定板固定时其中一台会看到明显椭圆，放宽
        dot_min_axis_ratio=0.35,
        order_rms_max_px=3.0,
        homography_rms_max_px=3.0,
        skip_bad_images=True,
        min_images=2,
        lm_verbose=False,
    )

    print()
    print("#" * 78)
    print("#  三轴平台世界坐标系标定 (v2: 质心位移 + 相对旋转)")
    print(f"#  相机标定: {calib_path}")
    print(f"#  LL={cfg.ll_key}, LR={cfg.lr_key}")
    print(f"#  x: {cfg.x_dir}")
    print(f"#  y: {cfg.y_dir}")
    print(f"#  z: {cfg.z_dir}")
    print("#" * 78)

    axis_dirs = {"x": cfg.x_dir, "y": cfg.y_dir, "z": cfg.z_dir}
    axis_results: dict[str, AxisResult] = {}

    for axis in "xyz":
        try:
            axis_results[axis] = process_axis(
                axis, axis_dirs[axis], cfg, cam_ll, cam_lr,
                board, opts, R32, log)
        except Exception as exc:
            print(f"\n[错误] 轴 {axis} 标定失败: {exc}")
            return 2

    ref = select_reference(axis_results, cfg, cam_ll, cam_lr,
                           board, opts, calib, log)
    O = np.array(ref["origin_camera2_mm"], dtype=np.float64)
    frame = build_frame(axis_results, O, cfg, log)
    quality, warnings = _quality(axis_results, cfg, ref, frame)

    if warnings:
        print()
        print("=" * 72)
        print("警告")
        print("=" * 72)
        for w in warnings:
            print(f"  [警告] {w}")

    t_rel = np.asarray(ref["stereo_translation_c2_to_c3_mm"],
                       dtype=np.float64)

    payload = {
        "format_version": 2,
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": "三轴步进平台 + 双远心相机的世界坐标系标定结果",
        "method": "centroid_displacement_and_stereo_rotation",
        "method_note": (
            "只用相机内参和两台相机的相对旋转 R32，不使用标定板位姿，"
            "因此标定板在三轴数据与相机标定时姿态不同也不影响结果。"
            "每一步取 49 点质心，由两台相机的质心位移联立解出三维位移。"
            f"文件名序号是拍摄序号，相邻两张之间电机走 "
            f"{cfg.motor_steps_per_capture} 步；拟合时自变量用"
            "“拍摄序号 × motor_steps_per_capture”，因此 axes 里的 "
            "step_mm_per_step 是每个电机步的位移。"),
        "assumption": "相机固定，标定板随平台移动；平台每走 "
                      f"{cfg.motor_steps_per_capture} 个电机步停稳后 LL/LR "
                      "各拍一张；平台运动时标定板不发生转动",
        "units": {"length": "mm", "pixel": "px",
                  "step": "motor step", "angle": "deg",
                  "capture_index": f"相邻拍摄序号相差 "
                                   f"{cfg.motor_steps_per_capture} motor steps"},
        "source": {
            "calib_json": str(calib_path),
            "ll_key": cfg.ll_key,
            "lr_key": cfg.lr_key,
            "frame": "camera2",
        },
        "cameras": {
            key: {
                "role": ("LL" if key == cfg.ll_key else "LR"),
                "alpha_px_per_mm": float(cameras[key]["alpha_px_per_mm"]),
                "beta_px_per_mm": float(cameras[key]["beta_px_per_mm"]),
                "gamma_px_per_mm": float(cameras[key]["gamma_px_per_mm"]),
                "k1_pixel": float(cameras[key]["k1_pixel"]),
                "k2_pixel": float(cameras[key]["k2_pixel"]),
                "u0": float(cameras[key]["u0"]),
                "v0": float(cameras[key]["v0"]),
                "pixel_size_mm": cameras[key].get("pixel_size_mm"),
            }
            for key in (cfg.ll_key, cfg.lr_key)
        },
        "stereo": {
            "R_c2_to_c3": R32.tolist(),
            "t_c2_to_c3_mm": t_rel.tolist(),
            "rotation_angle_deg": float(math.degrees(math.acos(
                float(np.clip((np.trace(R32) - 1.0) / 2.0, -1.0, 1.0))))),
            "translation_note": (
                "t 由参考点质心确定：P_c3 = R_c2_to_c3 @ P_c2 + t。"
                "t 的第三分量受远心深度不可观测的规范约束，取 0；"
                "改变它只会让所有世界点沿相机2 光轴整体平移，不影响轴方向"),
        },
        "pixel_to_world_procedure": [
            "1. LL 像素 (u2,v2)：去畸变得 (x2,y2)，"
            "Xc2=(x2-gamma2*y2/beta2)/alpha2，Yc2=y2/beta2；",
            "2. LR 像素 (u3,v3)：同理得 (Xc3,Yc3)；",
            "3. 解 P_cam2=(X,Y,Z)：X=Xc2, Y=Yc2，"
            "R32[0,:]@P_cam2+t[0]=Xc3，R32[1,:]@P_cam2+t[1]=Yc3 "
            "（4 个方程最小二乘）；",
            "4. P_world = world_from_camera_raw @ (P_cam2 - origin_camera_mm)。",
        ],
        "config": {
            "x_dir": cfg.x_dir, "y_dir": cfg.y_dir, "z_dir": cfg.z_dir,
            "board_nx": cfg.board_nx, "board_ny": cfg.board_ny,
            "pitch_mm": cfg.pitch_mm,
            "motor_steps_per_capture": cfg.motor_steps_per_capture,
            "steps_per_axis": cfg.steps_per_axis,
            "groups_per_axis": cfg.groups_per_axis,
            "reference_axis": cfg.reference_axis,
            "reference_group": cfg.reference_group,
            "reference_step": cfg.reference_step,
            "origin_depth_mm": cfg.origin_depth_mm,
            "axis_signs": dict(zip("xyz", cfg.axis_signs)),
        },
        "reference_point": ref,
        "axes": {
            a: {
                "direction_camera": r.direction.tolist(),
                "step_mm_per_step": r.step_mm,
                "step_mm_per_capture": r.step_mm * cfg.motor_steps_per_capture,
                "motor_steps_per_capture": cfg.motor_steps_per_capture,
                "step_mm_std": r.step_mm_std,
                "direction_scatter_deg": r.direction_scatter_deg,
                "line_rms_mm": r.line_rms_mm,
                "board_rotation_max_deg": r.rotation_max_deg,
                "groups": [
                    {
                        "group": g.group,
                        "direction_camera": g.direction.tolist(),
                        "step_mm_per_step": g.step_mm,
                        "step_mm_per_capture": (
                            g.step_mm * cfg.motor_steps_per_capture),
                        "line_rms_mm": g.line_rms_mm,
                        "board_rotation_max_deg": g.rotation_max_deg,
                        "scale_drift_max": g.scale_drift_max,
                        "steps": [s.step for s in g.steps],
                        "step_data": [
                            {
                                "step": s.step,
                                "motor_position": (
                                    s.step * cfg.motor_steps_per_capture),
                                "displacement_camera_mm": s.D.tolist(),
                                "stereo_residual_mm": s.stereo_residual_mm,
                                "board_rotation_deg": [s.rot2_deg,
                                                       s.rot3_deg],
                                "scale": [s.scale2, s.scale3],
                                "ll_image": s.ll_source,
                                "lr_image": s.lr_source,
                            }
                            for s in g.steps
                        ],
                        "skipped": g.skipped,
                    }
                    for g in r.groups
                ],
            }
            for a, r in axis_results.items()
        },
        "frame": frame,
        "quality": quality,
    }

    out_path = Path(cfg.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 72)
    print(f"标定结果已写入: {out_path}")
    print("=" * 72)

    if not getattr(args, "no_lm_refine", False):
        try:
            lm = refine_world_lm(axis_results, cam_ll, cam_lr, R32, cfg, log)
            jp, cp, tp = write_lm_outputs(lm, axis_results, cfg,
                                          out_path.parent, O)
            print()
            print("=" * 72)
            print("LM 精化结果")
            print("=" * 72)
            print("  各轴步数误差 RMS: ("
                  + ", ".join(f"{x:.2f}" for x in lm["step_rms_before"])
                  + ") -> ("
                  + ", ".join(f"{x:.2f}" for x in lm["step_rms_after"])
                  + ") 步")
            print(f"  参数 JSON : {jp}")
            print(f"  逐对 CSV  : {cp}")
            print(f"  报告      : {tp}")
        except Exception as exc:
            print(f"\n[警告] LM 精化失败（不影响原始标定结果）: {exc}")

    return 0


# ============================================================================
# 9. 命令行
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="三轴平台 + 双远心相机的世界坐标系标定",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--x-dir", default=None, help="x 轴数据文件夹")
    p.add_argument("--y-dir", default=None, help="y 轴数据文件夹")
    p.add_argument("--z-dir", default=None, help="z 轴数据文件夹")
    p.add_argument("--calib", default=None, help="相机标定 JSON")
    p.add_argument("--json-out", default=None, help="输出 JSON 路径")
    p.add_argument("--reference-axis", choices=["x", "y", "z"], default=None)
    p.add_argument("--reference-group", default=None,
                   help="参考 group 名；空=该轴第一组")
    p.add_argument("--reference-step", type=int, default=None,
                   help="参考步号；默认该组第一步")
    p.add_argument("--axis-signs", nargs=3, type=int, default=None,
                   metavar=("SX", "SY", "SZ"), help="三轴方向符号，通常 1 1 1")
    p.add_argument("--motor-steps-per-capture", type=int, default=None,
                   help="相邻两张照片之间电机走的步数（默认 100）")
    p.add_argument("--quiet", action="store_true",
                   help="不打印每个位置的识别细节")
    p.add_argument("--no-lm-refine", action="store_true",
                   help="跳过“以已知电机步相对位移为目标”的 LM 精化")
    return p


def make_config(args) -> WorldCalibConfig:
    cfg = WorldCalibConfig()
    for attr in ("x_dir", "y_dir", "z_dir", "calib_json", "json_out",
                 "reference_axis", "reference_group"):
        val = getattr(args, attr if attr != "calib_json" else "calib", None)
        if val is not None:
            setattr(cfg, attr, val)
    if args.reference_step is not None:
        cfg.reference_step = args.reference_step
    if args.axis_signs is not None:
        cfg.axis_signs = tuple(args.axis_signs)
    if args.motor_steps_per_capture is not None:
        cfg.motor_steps_per_capture = args.motor_steps_per_capture
    if args.quiet:
        cfg.verbose = False
    return cfg


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = make_config(args)
    try:
        return run(cfg, args)
    except KeyboardInterrupt:
        print("\n[中断]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
