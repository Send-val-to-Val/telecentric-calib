# -*- coding: utf-8 -*-
"""
远心相机 c2 / c3 标定程序（导入真实实验数据）
===============================================================================

运行方式
--------
    cd C:\\Users\\jack2\\Desktop\\微视觉\\telecentric_calib
    python calibrate_telecentric.py

默认从本文件同目录下的 data/c2 和 data/c3 读取图像：
    telecentric_calib/
        core.py                      共享算法
        calibrate_telecentric.py     本程序
        selftest_telecentric.py      合成数据自检程序
        data/
            c2/  *.bmp *.png ...     相机 c2 的全部标定图
            c3/  *.bmp *.png ...     相机 c3 的全部标定图

也可以不改代码，用命令行指定路径：
    python calibrate_telecentric.py --c2-dir D:\\data\\c2 --c3-dir D:\\data\\c3

图像命名建议包含 s1、s2，例如 c2_s1.bmp、c2_s2.bmp，
程序会用文件名子串自动找到"同一位姿、沿板 Z 平移 125 µm"的图像对；
找不到时退回第 1 张 / 最后 1 张，并打印警告。

单位约定（与论文一致）
----------------------
    标定板坐标 X/Y : mm
    像素坐标 u/v   : pixel
    内参 alpha/beta/gamma : pixel/mm
    平移 tx/ty     : mm
    放大倍数 m = alpha * 像元尺寸(mm)
    畸变 k1/k2     : 像素制（详见 core.py 顶部说明）

JSON 输出
---------
标定成功后自动写到 calibration_result.json（--json-out 可改路径，
--no-json 可关闭）。文件里包含：
    内参 alpha/beta/gamma、k1/k2、u0/v0、A 矩阵
    外参 R（3x3）、t（tx,ty）
    双目相对旋转 R_c2->c3、两相机光轴夹角
    重投影误差、每张图的 RMS
所有长度单位 mm，角度单位 deg，矩阵行优先。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path

import numpy as np

# Windows 下通过管道重定向输出时，默认编码可能是 GBK；统一成 UTF-8，避免中文乱码。
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from core import (CalibOptions, calibrate_camera, list_images,
                  print_comparison, print_result, result_to_dict,
                  rotation_angle_deg)


# ============================================================================
# 用户配置区：日常使用只需要改这里
# ============================================================================

_HERE = Path(r"C:\Users\jack2\Desktop\微视觉\telecentric_calib")

# 标定图文件夹（每个文件夹里放同一台相机的所有位姿图像）
C2_DIR = str(_HERE / "data" / "c2")
C3_DIR = str(_HERE / "data" / "c3")

# s1 / s2 图像对的文件名子串（不区分大小写）。
# s1 是参考位姿；s2 是同一姿态下沿标定板 Z 轴平移 Z_SHIFT_MM 后的位姿。
# 论文要求 s1/s2 是"同一板姿态、只沿板法向平移"，这样 Eq.(25) 才成立。
C2_PAIR_NAMES = ("s1", "s2")
C3_PAIR_NAMES = ("s1", "s2")

# ---- 标定板 ----
BOARD_NX, BOARD_NY = 7, 7          # 圆点阵列：7 列 × 7 行
PITCH_MM = 0.125                   # 相邻圆点间距 125 µm
# s1 -> s2 沿板法向的已知位移 125 µm。
# 符号约定：正值 = 板沿自身 +Z（即朝向相机/镜头）移动。若位移台是把板
# 推离相机，请填 -0.125；程序若发现参考位姿 r33>0 也会打印警告提醒。
Z_SHIFT_MM = 0.200

# ---- 相机 ----
PIXEL_SIZE_MM = 0.00375            # 像元尺寸 3.75 µm（用于换算放大倍数）
PRINCIPAL_POINT = None             # None = 图像中心；也可写 (512.0, 384.0)

# ---- 识别与质量控制 ----
DOT_MIN_AREA = None                # None = 按图像尺寸自动估计
DOT_MAX_AREA = None
DOT_MIN_CIRCULARITY = 0.55
ORDER_RMS_MAX_PX = 2.0             # 49 点排序允许的 RMS
HOMOGRAPHY_RMS_MAX_PX = 3.0        # 单张图仿射 DLT 允许的 RMS
SKIP_BAD_IMAGES = True             # 单张图失败时跳过，继续用其余图
MIN_IMAGES = 4                     # 论文：至少 4 张充分旋转的图

# ---- LM ----
HUBER_DELTA_PX = 2.0
LM_MAX_ITER = 120
LM_VERBOSE = True

# ---- 调试/覆盖 ----
DEBUG_DIR = None                   # 例如 str(_HERE / "debug")
ORDER_OVERRIDE_JSON = None         # 三角形识别失败时的人工覆盖表
ASSUME_COMMON_REFERENCE = True     # c2/c3 的 s1 是否是同一板位姿（双目标定前提）

# 标定结果默认自动存成这个 JSON；设为 "" 等价于 --no-json。
JSON_OUT = str(_HERE / "calibration_result.json")


# ============================================================================
# 命令行接口
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="远心相机 c2/c3 标定（论文 OLE 2014 方法，numpy 求解）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--c2-dir", default=C2_DIR, help="相机 c2 图像文件夹")
    p.add_argument("--c3-dir", default=C3_DIR, help="相机 c3 图像文件夹")
    p.add_argument("--only", choices=["both", "c2", "c3"], default="both",
                   help="只标定其中一台相机")

    p.add_argument("--c2-pair", nargs=2, default=list(C2_PAIR_NAMES),
                   metavar=("S1", "S2"), help="c2 的 s1/s2 文件名子串")
    p.add_argument("--c3-pair", nargs=2, default=list(C3_PAIR_NAMES),
                   metavar=("S1", "S2"), help="c3 的 s1/s2 文件名子串")

    p.add_argument("--board", nargs=2, type=int,
                   default=[BOARD_NX, BOARD_NY], metavar=("NX", "NY"),
                   help="圆点阵列列数、行数")
    p.add_argument("--pitch-mm", type=float, default=PITCH_MM,
                   help="圆点间距 (mm)")
    p.add_argument("--zd-mm", type=float, default=Z_SHIFT_MM,
                   help="s1->s2 沿板 Z 的位移 (mm)")
    p.add_argument("--pixel-size-mm", type=float, default=PIXEL_SIZE_MM,
                   help="像元尺寸 (mm)")
    p.add_argument("--principal-point", nargs=2, type=float, default=None,
                   metavar=("U0", "V0"),
                   help="主点/畸变中心 (pixel)；默认图像中心")

    p.add_argument("--dot-min-area", type=float, default=DOT_MIN_AREA)
    p.add_argument("--dot-max-area", type=float, default=DOT_MAX_AREA)
    p.add_argument("--min-circularity", type=float,
                   default=DOT_MIN_CIRCULARITY)
    p.add_argument("--order-rms-max", type=float, default=ORDER_RMS_MAX_PX)
    p.add_argument("--h-rms-max", type=float, default=HOMOGRAPHY_RMS_MAX_PX)
    p.add_argument("--min-images", type=int, default=MIN_IMAGES)
    p.add_argument("--no-skip", action="store_true",
                   help="任何一张图识别失败就直接报错（默认跳过坏图）")

    p.add_argument("--huber-delta", type=float, default=HUBER_DELTA_PX)
    p.add_argument("--lm-max-iter", type=int, default=LM_MAX_ITER)
    p.add_argument("--quiet-lm", action="store_true",
                   help="不打印 LM 每轮代价")

    p.add_argument("--debug-dir", default=DEBUG_DIR,
                   help="把识别到的点/角点/三角形画出来存到该目录")
    p.add_argument("--order-override", default=ORDER_OVERRIDE_JSON,
                   help='人工角点覆盖 JSON: {"文件名": 0..3 或 "TL"/"TR"/"BR"/"BL"}')
    p.add_argument("--no-common-reference", action="store_true",
                   help="c2/c3 的 s1 不是同一板位姿，不计算相对位姿")
    p.add_argument("--json-out", default=JSON_OUT,
                   help="标定结果 JSON 路径（默认 calibration_result.json）")
    p.add_argument("--no-json", action="store_true",
                   help="不写 JSON 文件")
    return p


def make_options(args: argparse.Namespace) -> CalibOptions:
    """把命令行参数打包成 core.CalibOptions。"""
    pp = None
    if args.principal_point is not None:
        pp = (float(args.principal_point[0]), float(args.principal_point[1]))

    return CalibOptions(
        board_nx=int(args.board[0]),
        board_ny=int(args.board[1]),
        pitch_mm=float(args.pitch_mm),
        z_shift_mm=float(args.zd_mm),
        pixel_size_mm=float(args.pixel_size_mm),
        principal_point=pp,
        dot_min_area=args.dot_min_area,
        dot_max_area=args.dot_max_area,
        dot_min_circularity=float(args.min_circularity),
        order_rms_max_px=float(args.order_rms_max),
        homography_rms_max_px=float(args.h_rms_max),
        skip_bad_images=not args.no_skip,
        min_images=int(args.min_images),
        huber_delta_px=float(args.huber_delta),
        lm_max_iter=int(args.lm_max_iter),
        lm_verbose=not args.quiet_lm,
        debug_dir=args.debug_dir,
        order_override_json=args.order_override,
        assume_common_reference=not args.no_common_reference,
    )


# ============================================================================
# 主流程
# ============================================================================

def run_one(camera: str, directory: str, pair_spec, opts: CalibOptions):
    """
    标定一台相机。失败时返回 None 而不终止另一台相机。
    """
    print()
    print("#" * 78)
    print(f"#  相机 {camera}")
    print(f"#  图像文件夹: {directory}")
    print(f"#  s1/s2 子串: {pair_spec}")
    print(f"#  标定板: {opts.board_nx}x{opts.board_ny}, "
          f"间距 {opts.pitch_mm * 1000:.1f} um, Zd={opts.z_shift_mm} mm")
    print("#" * 78)

    try:
        paths = list_images(directory)
    except FileNotFoundError as exc:
        print(f"[错误] {exc}")
        print("       请把该相机的标定图放进这个文件夹，"
              "或用 --c2-dir / --c3-dir 指定别的路径。")
        return None

    if not paths:
        print(f"[错误] 文件夹里没有支持的图像: {directory}")
        print("       支持格式: " + ", ".join(sorted(
            {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"})))
        return None

    print(f"找到 {len(paths)} 张图像: "
          + ", ".join(p.name for p in paths[:5])
          + (" ..." if len(paths) > 5 else ""))

    try:
        res = calibrate_camera(camera, paths, pair_spec, opts)
    except Exception as exc:
        print(f"[错误] 相机 {camera} 标定失败: {exc}")
        return None

    print_result(res, opts.pixel_size_mm)
    return res


def build_result_json(results: dict, opts: CalibOptions) -> dict:
    """
    把 c2/c3 的结果整理成一份自描述的 JSON。

    给 AI/伺服程序装订结构体时，看这一份就够了：
      * 单位、坐标系约定写在 units / coordinate_system 里；
      * 矩阵一律行优先、嵌套 list；
      * 双目夹角同时给旋转矩阵夹角和光轴夹角。
    """
    payload = {
        "format_version": 1,
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "units": {
            "length": "mm",
            "pixel": "px",
            "alpha_beta_gamma": "px/mm",
            "angle": "deg",
        },
        "coordinate_system": {
            "world": "标定板坐标系（参考位姿 s1）：原点为三角形标记所在的"
                     "网格角点，Z 沿板法向，s1 板平面为 Z=0",
            "camera": "相机坐标系：Xc/Yc 与图像 u/v 同向；远心正交投影，"
                      "没有 1/Z 除法",
            "R_ref": "3x3 旋转矩阵，世界(板) -> 相机，行优先",
            "t_ref_mm": "[tx, ty]，单位 mm；tz 在正交模型下不可观测，视为 0",
            "distortion": "像素制径向畸变: u = u0 + x*(1 + k1*r^2 + k2*r^4)，"
                          "r^2 = x^2 + y^2，x/y 为相对主点的像素偏移",
        },
        "cameras": {},
    }

    for camera, res in results.items():
        item = result_to_dict(res)

        # 每张图的 R/t 只是标定中间量，装订只需要参考位姿 s1 的 R_ref/t_ref_mm。
        item.pop("R_all", None)
        item.pop("t_all_mm", None)

        # 放大倍数与两个“夹角”，方便直接写进伺服参数表
        item["pixel_size_mm"] = float(opts.pixel_size_mm)
        item["magnification"] = {
            "m_u": float(res.alpha * opts.pixel_size_mm),
            "m_v": float(res.beta * opts.pixel_size_mm),
        }
        item["pixel_axes_angle_deg"] = math.degrees(
            math.atan2(res.alpha, -res.gamma))
        item["board_tilt_deg"] = math.degrees(math.acos(
            float(np.clip(abs(res.R_ref[2, 2]), 0.0, 1.0))))

        # 把终端里的告警也写进 JSON，装订程序可以据此拒绝使用
        warnings = []
        if res.sign_quality > 0.3:
            warnings.append(
                f"s1/s2 符号质量偏差 {res.sign_quality:.3f} > 0.3，"
                "s1/s2 可能不是同姿态、只沿板 Z 平移；R 的第三列可能不可靠")
        if res.rms > 0.5:
            warnings.append(
                f"重投影 RMS {res.rms:.3f} px > 0.5 px，建议检查识别/位姿多样性")
        if warnings:
            item["warnings"] = warnings

        payload["cameras"][camera] = item

    # ---- 双目关系 ----
    if "c2" in results and "c3" in results:
        if opts.assume_common_reference:
            R_rel = results["c3"].R_ref @ results["c2"].R_ref.T
            z2 = results["c2"].R_ref[2, :]
            z3 = results["c3"].R_ref[2, :]
            axis_ang = math.degrees(math.acos(
                float(np.clip(z2 @ z3, -1.0, 1.0))))
            payload["stereo"] = {
                "R_c2_to_c3": R_rel.tolist(),
                "rotation_angle_deg": float(
                    rotation_angle_deg(np.eye(3), R_rel)),
                "optical_axis_angle_deg": float(axis_ang),
                "note": "仅当 c2/c3 的 s1 为同一板位姿时有物理意义",
            }
        else:
            payload["stereo"] = {
                "available": False,
                "note": "配置为 c2/c3 的 s1 不是同一板位姿，未计算相对位姿",
            }

    return payload


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    opts = make_options(args)

    results = {}

    if args.only in ("both", "c2"):
        res2 = run_one("c2", args.c2_dir, args.c2_pair, opts)
        if res2 is not None:
            results["c2"] = res2

    if args.only in ("both", "c3"):
        res3 = run_one("c3", args.c3_dir, args.c3_pair, opts)
        if res3 is not None:
            results["c3"] = res3

    # ---- 双目相对位姿 ----
    if "c2" in results and "c3" in results:
        print_comparison(results["c2"], results["c3"],
                         assume_common_reference=opts.assume_common_reference)

    # ---- JSON 输出 ----
    if results and not args.no_json and args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(build_result_json(results, opts), f,
                      ensure_ascii=False, indent=2)
        print(f"\n标定结果已写入: {path}")

    if not results:
        print("\n[失败] 没有完成任何一台相机的标定。")
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
