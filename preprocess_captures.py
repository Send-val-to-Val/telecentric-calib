# -*- coding: utf-8 -*-
"""
批量预处理 captures 里的标定板图片：锐化 + 二值化
===============================================================================

流程（每张图）：

    灰度 -> 局部背景归一化（去光照不均）
         -> 反锐化掩膜（unsharp mask）锐化
         -> Otsu 二值化
         -> 5x5 闭运算补掉反光造成的小白洞

默认**不覆盖原图**，输出到 captures_processed/，目录结构与 captures/
完全一致，文件名后缀统一改成 .png（二值图用 PNG 无损保存）。

用法
----
    python preprocess_captures.py
    python preprocess_captures.py --in-dir captures --out-dir captures_processed
    python preprocess_captures.py --inplace          # 直接覆盖原图（谨慎）
    python preprocess_captures.py --amount 1.2 --sigma 1.2
    python preprocess_captures.py --no-normalize     # 不做光照归一化
    python preprocess_captures.py --no-close         # 不做闭运算

注意：二值化后只剩 0/255，标定程序做亚像素质心时会损失一点精度；
如果原图本身识别正常，通常直接用灰度图效果更好。本脚本主要用于
对比度低、光照不均、边缘发虚时的抢救。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

_HERE = Path(__file__).resolve().parent
IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def read_image(path: Path) -> np.ndarray:
    """支持中文路径。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def write_image(path: Path, img: np.ndarray) -> None:
    """支持中文路径；按后缀编码。"""
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    else:
        ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"无法编码图片: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def process(gray: np.ndarray, *, bg_sigma: float, sharpen_sigma: float,
            amount: float, use_normalize: bool, threshold: str,
            fixed_thresh: int, use_close: bool) -> np.ndarray:
    """灰度图 -> 二值图。"""
    img = gray

    if use_normalize and bg_sigma > 0:
        # 用大尺度高斯估计背景，再相除，压掉光照不均
        bg = cv2.GaussianBlur(img, (0, 0), bg_sigma)
        img = cv2.divide(img, bg, scale=255.0)
        img = np.clip(img, 0, 255).astype(np.uint8)

    if sharpen_sigma > 0 and amount > 0:
        blur = cv2.GaussianBlur(img, (0, 0), sharpen_sigma)
        img = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
        img = np.clip(img, 0, 255).astype(np.uint8)

    if threshold == "fixed":
        _, binary = cv2.threshold(img, fixed_thresh, 255,
                                  cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(img, 0, 255,
                                  cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    if use_close:
        # 5x5 比 3x3 更能补掉圆点内部的反光缺口；
        # 圆点直径 ~28px，不会被闭运算粘连
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  np.ones((5, 5), np.uint8))
    return binary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="批量锐化 + 二值化 captures 里的图片")
    p.add_argument("--in-dir", default=str(_HERE / "captures"))
    p.add_argument("--out-dir", default=str(_HERE / "captures_processed"))
    p.add_argument("--inplace", action="store_true",
                   help="直接覆盖原图（不推荐，二值图建议用 PNG）")
    p.add_argument("--amount", type=float, default=1.0,
                   help="锐化强度；0=不锐化；过大容易把圆点内的反光放大成缺口")
    p.add_argument("--sigma", type=float, default=1.5,
                   help="锐化半径（高斯 sigma）")
    p.add_argument("--bg-sigma", type=float, default=25.0,
                   help="光照归一化的背景尺度；0=关闭")
    p.add_argument("--no-normalize", action="store_true",
                   help="不做光照归一化")
    p.add_argument("--no-close", action="store_true",
                   help="不做 3x3 闭运算")
    p.add_argument("--threshold", choices=["otsu", "fixed"], default="otsu")
    p.add_argument("--fixed-thresh", type=int, default=128)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    if not in_dir.is_dir():
        print(f"[错误] 输入文件夹不存在: {in_dir}")
        return 2

    images = sorted(
        (f for f in in_dir.rglob("*")
         if f.is_file() and f.suffix.lower() in IMAGE_EXTS),
        key=lambda f: str(f).lower())
    if not images:
        print(f"[错误] {in_dir} 里没有图片")
        return 2

    n_ok = 0
    for src in images:
        rel = src.relative_to(in_dir)
        if args.inplace:
            dst = src
        else:
            dst = out_dir / rel.with_suffix(".png")

        try:
            gray = read_image(src)
            binary = process(
                gray,
                bg_sigma=args.bg_sigma,
                sharpen_sigma=args.sigma,
                amount=args.amount,
                use_normalize=not args.no_normalize,
                threshold=args.threshold,
                fixed_thresh=args.fixed_thresh,
                use_close=not args.no_close,
            )
            write_image(dst, binary)
            n_ok += 1
            if not args.quiet:
                dark = binary.size - int(np.count_nonzero(binary))
                print(f"  {rel} -> {dst.name}  "
                      f"({gray.shape[1]}x{gray.shape[0]}, "
                      f"暗像素 {100.0 * dark / binary.size:.1f}%)")
        except Exception as exc:
            print(f"  [失败] {rel}: {exc}")

    print()
    print(f"完成: {n_ok}/{len(images)} 张")
    if not args.inplace:
        print(f"输出目录: {out_dir}")
        print("把 calibrate_world.py 里的 x_dir/y_dir/z_dir 指到该目录下"
              "对应的 x/y/z 即可。")
    return 0 if n_ok == len(images) else 1


if __name__ == "__main__":
    sys.exit(main())
