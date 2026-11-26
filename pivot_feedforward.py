# -*- coding: utf-8 -*-
"""
基于枢轴（RCM）标定结果的前馈：偏航/俯仰 -> 三轴位置
===============================================================================

模型（与 calibrate_axis.py 一致，全部在 LL 相机坐标系中）：

    板中心(枢轴)  P = t + R(yaw, pitch) · v
    t             = 步数 · T          （T 为 3x3，每步的三轴位移）
    R(yaw, pitch) = R_a(α·yaw) · R_b(β·pitch)

初始化时由当前的 X/Y/Z、yaw、pitch 反算出枢轴 P：

    P = t(x, y, z) + R(yaw, pitch) · v

之后每输入一组新的 yaw/pitch，就解出保持 P 不动所需的三轴位置：

    x, y, z = [P - R(yaw, pitch) · v] · T⁻¹

用法
----
    from pivot_feedforward import PivotFeedforward

    ff = PivotFeedforward()                     # 默认读 captures_axis/axis_calibration.json
    ff.initialize(x=86, y=138, z=722, yaw=0, pitch=0)   # 上电时的当前位置（步）
    x, y, z = ff(yaw=100, pitch=100)            # 输出三轴应在的位置（步，浮点）

- 输出是**绝对位置**（步），可直接下发；需要整数时自行 round。
- 任何时候都可以重新 initialize()（例如换工件/重新对枢轴后）。
- 标定 JSON 里的杆向量与轴向都来自枢轴标定结果，若重新标定只需更新 JSON。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["PivotFeedforward", "DEFAULT_CALIBRATION"]

DEFAULT_CALIBRATION = (Path(__file__).resolve().parent /
                       "captures_axis" / "axis_calibration.json")


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def _expm(w: np.ndarray) -> np.ndarray:
    """Rodrigues 公式：旋转向量 -> 3x3 旋转矩阵。"""
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    K = _skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


class PivotFeedforward:
    """保持枢轴不动的五轴前馈（三轴线性 + 偏航 + 俯仰）。"""

    def __init__(self, calibration_path=None, calibration: dict | None = None):
        if calibration is None:
            path = Path(calibration_path) if calibration_path \
                else DEFAULT_CALIBRATION
            calibration = json.loads(path.read_text(encoding="utf-8"))
        self.calibration = calibration

        self.yaw_axis = np.asarray(calibration["yaw"]["axis_camera2"],
                                   dtype=float)
        self.pitch_axis = np.asarray(calibration["pitch"]["axis_camera2"],
                                     dtype=float)
        self.yaw_rad_per_step = float(calibration["yaw"]["rad_per_step"])
        self.pitch_rad_per_step = float(calibration["pitch"]["rad_per_step"])

        self.rod_vector = np.asarray(
            calibration["pivot"]["rod_vector_camera2_mm"], dtype=float)
        self.rod_length = float(np.linalg.norm(self.rod_vector))

        self.T = np.asarray(
            calibration["translation_mapping"]["matrix_camera2_per_step"],
            dtype=float)
        self._T_inv = np.linalg.inv(self.T)

        self._pivot = None
        self._initial_steps = None
        self._initial_angles = None

    # ------------------------------------------------------------------
    def rotation(self, yaw: float, pitch: float) -> np.ndarray:
        """(yaw, pitch) 步数 -> 3x3 旋转矩阵（相机系）。"""
        return (_expm(self.yaw_rad_per_step * float(yaw) * self.yaw_axis)
                @ _expm(self.pitch_rad_per_step * float(pitch)
                        * self.pitch_axis))

    def _steps_to_translation(self, steps: np.ndarray) -> np.ndarray:
        return np.asarray(steps, dtype=float) @ self.T

    def _translation_to_steps(self, t: np.ndarray) -> np.ndarray:
        return np.asarray(t, dtype=float) @ self._T_inv

    # ------------------------------------------------------------------
    def initialize(self, x, y, z, yaw: float, pitch: float) -> tuple:
        """用当前三轴位置和角度初始化，反算枢轴点。返回输入的三轴位置。"""
        s0 = np.array([x, y, z], dtype=float)
        t0 = self._steps_to_translation(s0)
        self._pivot = t0 + self.rotation(yaw, pitch) @ self.rod_vector
        self._initial_steps = s0.copy()
        self._initial_angles = (float(yaw), float(pitch))
        return tuple(float(v) for v in s0)

    @property
    def initialized(self) -> bool:
        return self._pivot is not None

    @property
    def pivot_camera2_mm(self) -> np.ndarray:
        if self._pivot is None:
            raise RuntimeError("尚未 initialize()")
        return self._pivot.copy()

    # ------------------------------------------------------------------
    def __call__(self, yaw: float, pitch: float) -> tuple:
        """给定偏航/俯仰步数，返回三轴应处的位置（步，浮点）。"""
        if self._pivot is None:
            raise RuntimeError("尚未 initialize()，请先输入当前 x/y/z 与 yaw/pitch")
        t = self._pivot - self.rotation(yaw, pitch) @ self.rod_vector
        s = self._translation_to_steps(t)
        return tuple(float(v) for v in s)

    position_steps = __call__

    def rounded(self, yaw: float, pitch: float) -> tuple:
        """同 __call__，但输出四舍五入后的整数步。"""
        return tuple(int(round(v)) for v in self(yaw, pitch))

    def __repr__(self) -> str:
        state = "未初始化" if self._pivot is None else \
            f"枢轴={np.round(self._pivot, 3).tolist()}"
        return (f"PivotFeedforward(杆长={self.rod_length:.2f} mm, "
                f"yaw={1.0 / np.degrees(self.yaw_rad_per_step):.1f} 步/°, "
                f"pitch={1.0 / np.degrees(self.pitch_rad_per_step):.1f} 步/°, "
                f"{state})")


# ============================================================================
# 自检：用标定数据回放，比较前馈预测与记录的 X/Y/Z
# ============================================================================

def _self_test() -> int:
    calib_path = DEFAULT_CALIBRATION
    capture_dir = calib_path.parent
    feed = PivotFeedforward(calibration_path=calib_path)

    records = []
    for folder in sorted((p for p in capture_dir.iterdir() if p.is_dir()),
                         key=lambda p: int(p.name)):
        rec = json.loads((folder / "data.json").read_text(encoding="utf-8"))
        rec["folder"] = folder.name
        records.append(rec)

    ref = next(r for r in records
               if r["1380_1"] == 0 and r["1380_2"] == 0)
    feed.initialize(ref["X"], ref["Y"], ref["Z"],
                    ref["1380_1"], ref["1380_2"])
    print(feed)
    print(f"初始姿态: X={ref['X']} Y={ref['Y']} Z={ref['Z']} "
          f"yaw={ref['1380_1']} pitch={ref['1380_2']}")
    print()
    print(f"{'文件夹':>6}{'yaw':>7}{'pitch':>7}"
          f"{'预测X':>10}{'记录X':>8}{'预测Y':>10}{'记录Y':>8}"
          f"{'预测Z':>10}{'记录Z':>8}{'误差(步)':>10}")
    err = []
    for rec in records:
        pred = np.array(feed(rec["1380_1"], rec["1380_2"]))
        rec_steps = np.array([rec["X"], rec["Y"], rec["Z"]], float)
        e = np.linalg.norm(pred - rec_steps)
        err.append(e)
        print(f"{rec.get('folder', ''):>6}{rec['1380_1']:>7}{rec['1380_2']:>7}"
              f"{pred[0]:>10.1f}{rec['X']:>8}{pred[1]:>10.1f}{rec['Y']:>8}"
              f"{pred[2]:>10.1f}{rec['Z']:>8}{e:>10.1f}")
    err = np.array(err)
    print()
    print(f"三轴位置误差: rms={np.sqrt(np.mean(err ** 2)):.1f} 步, "
          f"max={err.max():.1f} 步")

    step_mm = np.array([
        feed.calibration["translation_mapping"]["step_mm_per_step"][a]
        for a in "xyz"])
    diff = np.array([
        np.array(feed(r["1380_1"], r["1380_2"])) -
        np.array([r["X"], r["Y"], r["Z"]], float) for r in records])
    for k, a in enumerate("xyz"):
        rms = float(np.sqrt(np.mean(diff[:, k] ** 2)))
        print(f"  {a}: rms {rms:7.1f} 步 ({rms * step_mm[k] * 1000:6.2f} µm), "
              f"max {np.abs(diff[:, k]).max():7.1f} 步")
    print("  说明: 前馈按刚性枢轴模型计算，未建模平台的重复性/背隙；"
          "偏航档内残差约 0.011 mm，俯仰档之间 X/Y/Z 记录值本身不一致，"
          "因此俯仰方向误差较大，建议由闭环修正。")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
