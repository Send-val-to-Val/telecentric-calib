# -*- coding: utf-8 -*-
"""
solve_steps_cpp 最小调用示例
===============================================================================

用法：
    python examples/python_example.py LL.png LR.png

也可以在其它程序里直接：

    from solve_steps_cpp import solve_steps
    steps = solve_steps(img_ll, img_lr)     # {'x': ..., 'y': ..., 'z': ...}
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solve_steps_cpp import reset_kalman, solve_steps  # noqa: E402


def read_gray(path: str) -> np.ndarray:
    """支持中文路径的灰度读取（黑白相机推荐，DLL 内不再做 BGR->灰度）。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"无法读取图片: {path}")
    return img


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2

    img_ll = read_gray(sys.argv[1])
    img_lr = read_gray(sys.argv[2])

    reset_kalman()          # 单次测量，清空时序滤波状态
    steps = solve_steps(img_ll, img_lr)
    print(steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
