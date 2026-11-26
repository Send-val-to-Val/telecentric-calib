# -*- coding: utf-8 -*-
"""
solve_steps 的 C++ 加速版 Python 接口
===============================================================================

通过 ctypes 调用 ``telecentric.dll``，用法与原来的 ``solve_steps.py``
完全一致：

    import cv2
    from solve_steps_cpp import init, solve_steps

    img_ll = cv2.imread("LL.png", cv2.IMREAD_GRAYSCALE)   # 黑白相机直接传灰度
    img_lr = cv2.imread("LR.png", cv2.IMREAD_GRAYSCALE)
    init()  # 标定原点，可用 init(x_mm, y_mm, z_mm) 装定其他锁定点
    steps = solve_steps(img_ll, img_lr)
    # steps = {'x': -199, 'y': -3, 'z': -9}

- 输入：任意形状为 (h, w) / (h, w, 1) / (h, w, 3) / (h, w, 4) 的 uint8
  numpy 数组。单通道直接使用；彩色按 OpenCV 的 BGR2GRAY 系数转灰度（B 在前）。
- 输出：``{'x': int, 'y': int, 'z': int}``，到当前锁定点所需的电机步数。
- 识别失败抛 ``RuntimeError``，参数不合法抛 ``ValueError``。

DLL 查找顺序：环境变量 ``TELECENTRIC_DLL`` → 源码树中的
``bin/telecentric.dll``（保证刚编译的版本优先）→ 本包目录内的
``telecentric.dll``（wheel 安装后的位置）。

时序卡尔曼滤波默认开启，跨调用保存状态（适合伺服逐帧控制）；
对互相独立的照片，调 ``reset_kalman()`` 或先 ``set_kalman_enabled(False)``。
ROI 跟踪同样是跨调用状态，大幅挪动标定板后可调 ``reset_roi()``。
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

__version__ = "1.1.0"

__all__ = [
    "init",
    "solve_steps",
    "reset_roi",
    "set_roi_size",
    "set_kalman_enabled",
    "kalman_enabled",
    "reset_kalman",
    "set_kalman_params",
    "library_path",
]

_HERE = Path(__file__).resolve().parent


def _find_library() -> Path:
    env = os.environ.get("TELECENTRIC_DLL")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates += [
        _HERE.parent / "bin" / "telecentric.dll",           # 源码树（最新）
        _HERE / "telecentric.dll",                          # wheel 包内
        _HERE.parent / "C++" / "bin" / "telecentric.dll",   # 旧目录结构
    ]
    for path in candidates:
        if path.is_file():
            return path
    tried = "\n".join(f"  {p}" for p in candidates)
    raise OSError(
        "找不到 telecentric.dll。请用 pip 安装 solve_steps_cpp 的 wheel，"
        "或先运行 build.bat 编译，或用环境变量 TELECENTRIC_DLL 指定路径。"
        "已尝试:\n" + tried)


def _load(path: Path) -> ctypes.CDLL:
    if sys.platform == "win32":
        lib = ctypes.WinDLL(str(path))
    else:
        lib = ctypes.CDLL(str(path))

    lib.tele_init.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.tele_init.restype = ctypes.c_int
    lib.tele_solve_steps.restype = ctypes.c_int
    lib.tele_solve_steps.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.tele_last_error.restype = ctypes.c_char_p
    lib.tele_last_error.argtypes = []

    lib.tele_reset_roi.restype = None
    lib.tele_reset_roi.argtypes = []
    lib.tele_set_roi_size.restype = None
    lib.tele_set_roi_size.argtypes = [ctypes.c_int, ctypes.c_int]

    lib.tele_set_kalman_enabled.restype = None
    lib.tele_set_kalman_enabled.argtypes = [ctypes.c_int]
    lib.tele_kalman_enabled.restype = ctypes.c_int
    lib.tele_kalman_enabled.argtypes = []
    lib.tele_reset_kalman.restype = None
    lib.tele_reset_kalman.argtypes = []
    lib.tele_set_kalman_params.restype = None
    lib.tele_set_kalman_params.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double]
    return lib


_LIB_PATH = _find_library()
_LIB = _load(_LIB_PATH)


def library_path() -> Path:
    """返回当前加载的 DLL 路径。"""
    return _LIB_PATH


# ============================================================================
# 输入检查
# ============================================================================

def _prepare(img, name: str):
    """检查 dtype/维度，转成连续内存，返回 (数组, 宽, 高, 行字节数, 通道数)。"""
    if not isinstance(img, np.ndarray):
        img = np.asarray(img)
    if img.dtype != np.uint8:
        raise TypeError(f"{name} 的 dtype 必须是 uint8，实际为 {img.dtype}")

    if img.ndim == 2:
        h, w = img.shape
        channels = 1
    elif img.ndim == 3 and img.shape[2] in (1, 3, 4):
        h, w, channels = img.shape
    else:
        raise ValueError(
            f"{name} 的形状应为 (h,w) 或 (h,w,1/3/4)，实际为 {img.shape}")
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} 尺寸非法: {img.shape}")

    arr = np.ascontiguousarray(img)
    return arr, w, h, arr.strides[0], channels


def _error_text() -> str:
    raw = _LIB.tele_last_error()
    if not raw:
        return "未知错误"
    return raw.decode("utf-8", errors="replace")


# ============================================================================
# 对外接口
# ============================================================================

def init(*target_world_mm) -> None:
    """装定 DLL 共享的世界系锁定点 (mm)，接受三个数或一个三元组。init() 恢复原点。"""
    if not target_world_mm:
        target_world_mm = (0.0, 0.0, 0.0)
    elif len(target_world_mm) == 1:
        target_world_mm = target_world_mm[0]
    target = np.asarray(target_world_mm, dtype=np.float64)
    if target.shape != (3,):
        raise ValueError("锁定点需要三个世界坐标 (x, y, z)，单位 mm")
    if _LIB.tele_init(*target) != 0:
        raise ValueError(_error_text())


def solve_steps(img_ll, img_lr) -> dict:
    """解算两台远心相机图像，返回到当前锁定点所需的步数。

    参数
    ----
    img_ll, img_lr : numpy.ndarray
        uint8 灰度或 BGR/BGRA 图像（cv2.imread 的结果即可）。

    返回
    ----
    dict
        ``{'x': int, 'y': int, 'z': int}``
    """
    ll, ll_w, ll_h, ll_step, ll_ch = _prepare(img_ll, "img_ll")
    lr, lr_w, lr_h, lr_step, lr_ch = _prepare(img_lr, "img_lr")

    out = (ctypes.c_int * 3)()
    rc = _LIB.tele_solve_steps(
        ll.ctypes.data, ll_w, ll_h, int(ll_step), ll_ch,
        lr.ctypes.data, lr_w, lr_h, int(lr_step), lr_ch,
        out)

    if rc == -2:
        raise ValueError(_error_text())
    if rc != 0:
        raise RuntimeError(_error_text())
    return {"x": int(out[0]), "y": int(out[1]), "z": int(out[2])}


def reset_roi() -> None:
    """清空 ROI 缓存，下一帧用全图重新识别（相机或标定板大幅移动后调用）。"""
    _LIB.tele_reset_roi()


def set_roi_size(width: int, height: int) -> None:
    """修改 ROI 窗口尺寸（默认 800x600）。"""
    _LIB.tele_set_roi_size(int(width), int(height))


def set_kalman_enabled(enabled: bool) -> None:
    """开关时序卡尔曼滤波（默认开启；切换会清空滤波状态）。"""
    _LIB.tele_set_kalman_enabled(1 if enabled else 0)


def kalman_enabled() -> bool:
    """当前是否开启卡尔曼滤波。"""
    return bool(_LIB.tele_kalman_enabled())


def reset_kalman() -> None:
    """清空卡尔曼状态，下一帧重新初始化。"""
    _LIB.tele_reset_kalman()


def set_kalman_params(meas_sigma_steps: float = 2.0,
                      accel_sigma_steps_per_frame2: float = 0.5,
                      gate_steps: float = 8.0) -> None:
    """设置卡尔曼参数：测量噪声 σ（步）、每帧加速度噪声 σ（步/帧²）、机动门限（步）。"""
    _LIB.tele_set_kalman_params(
        float(meas_sigma_steps),
        float(accel_sigma_steps_per_frame2),
        float(gate_steps))
