# -*- coding: utf-8 -*-
"""
solve_steps 测试程序
===============================================================================

遍历 captures/ 下的 x / y / z 三个文件夹，调用 solve_steps 解算每对
LL/LR 照片回到世界原点的步数，再以每个文件夹里 g1 的第一张照片为参考，
输出各组照片相对于 g1 移动了多少个电机步。

定义：
    移动步数 = g1 参考照片的回原点步数 - 当前照片的回原点步数
    正值表示平台沿该轴电机正方向移动。

用法：
    python test.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

from solve_steps_cpp import reset_roi, solve_steps

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
PROCESSED = ROOT / "captures_processed"
IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ============================================================================
# 图片发现与配对
# ============================================================================

def _natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", text)]


def _step_number(path: Path):
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: _natural_key(p.name))


def _pair_by_number(ll_imgs: list[Path],
                    lr_imgs: list[Path]) -> list[tuple[int, Path, Path]]:
    ll_nums = [_step_number(p) for p in ll_imgs]
    lr_nums = [_step_number(p) for p in lr_imgs]
    ok = (all(n is not None for n in ll_nums + lr_nums)
          and len(set(ll_nums)) == len(ll_nums)
          and len(set(lr_nums)) == len(lr_nums)
          and set(ll_nums) == set(lr_nums))
    if ok:
        lr_map = {n: p for n, p in zip(lr_nums, lr_imgs)}
        return [(n, p, lr_map[n])
                for n, p in sorted(zip(ll_nums, ll_imgs))]

    if len(ll_imgs) != len(lr_imgs):
        raise ValueError(
            f"LL/LR 图片数量不一致: {len(ll_imgs)} vs {len(lr_imgs)}")
    return [(i, a, b) for i, (a, b) in enumerate(zip(ll_imgs, lr_imgs))]


def group_pairs(group_dir: Path) -> list[tuple[int, Path, Path]]:
    """返回 [(步号, LL路径, LR路径), ...]，支持子文件夹和平铺两种布局。"""
    ll_dir = group_dir / "LL"
    lr_dir = group_dir / "LR"

    if ll_dir.is_dir() and lr_dir.is_dir():
        ll_imgs = _list_images(ll_dir)
        lr_imgs = _list_images(lr_dir)
    else:
        all_imgs = _list_images(group_dir)
        ll_imgs = [p for p in all_imgs if p.stem.lower().startswith("ll")]
        lr_imgs = [p for p in all_imgs if p.stem.lower().startswith("lr")]

    if not ll_imgs or not lr_imgs:
        return []
    return _pair_by_number(ll_imgs, lr_imgs)


# ============================================================================
# 读图与解算（原图失败时用 captures_processed 的副本）
# ============================================================================

def _read_image(path: Path):
    # 路径里有中文，Windows 下 cv2.imread 会失败，改用 fromfile + imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def _processed_candidate(path: Path):
    parts = list(path.parts)
    for i, part in enumerate(parts):
        if part == "captures":
            cand_dir = Path(*parts[:i], "captures_processed",
                            *parts[i + 1:-1])
            for ext in IMAGE_EXTS:
                cand = cand_dir / (path.stem + ext)
                if cand.is_file():
                    return cand
            return None
    return None


def solve_pair(ll_path: Path, lr_path: Path) -> dict[str, int]:
    """解算一对照片；原图识别失败时自动改用预处理图。"""
    try:
        return solve_steps(_read_image(ll_path), _read_image(lr_path))
    except Exception:
        alt_ll = _processed_candidate(ll_path)
        alt_lr = _processed_candidate(lr_path)
        if alt_ll is None or alt_lr is None:
            
            raise
        return solve_steps(_read_image(alt_ll), _read_image(alt_lr))


# ============================================================================
# 主流程
# ============================================================================

def test_axis(axis: str) -> None:
    axis_dir = CAPTURES / axis
    if not axis_dir.is_dir():
        print(f"\n[{axis}] 文件夹不存在: {axis_dir}")
        return

    groups = sorted(
        (p for p in axis_dir.iterdir()
         if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: _natural_key(p.name))
    if not groups:
        print(f"\n[{axis}] 没有 group 子文件夹")
        return

    # 先完整解算，再统一打印（参考点必须取 g1 的第一个成功位置）
    rows: list[tuple[str, int, dict[str, int] | None, str]] = []
    reference = None  # (group_name, step, steps)

    empty_groups = []
    for group in groups:
        pairs = group_pairs(group)
        if not pairs:
            empty_groups.append(group.name)
            continue

        reset_roi()  # 每组重新全图识别，避免跨组位置跳变
        for step, ll_path, lr_path in pairs:
            try:
                steps = solve_pair(ll_path, lr_path)
            except Exception as exc:
                rows.append((group.name, step, None,
                             str(exc).splitlines()[0]))
                continue

            if reference is None:
                reference = (group.name, step, steps)

            ref_steps = reference[2]
            move = {a: ref_steps[a] - steps[a] for a in "xyz"}
            rows.append((group.name, step, move, ""))

    print()
    print("=" * 72)
    if reference is None:
        print(f"[{axis}] 没有任何照片解算成功")
        print("=" * 72)
        return

    print(f"[{axis}] 参考: {axis}/{reference[0]} step {reference[1]}")
    print("=" * 72)
    print(f"{'组':<6}{'步号':>6}{'Δx(步)':>12}{'Δy(步)':>12}{'Δz(步)':>12}")
    print("-" * 72)

    for group_name, step, move, error in rows:
        if move is None:
            if step < 0:
                print(f"{group_name:<6}{'--':>6}  ({error})")
            else:
                print(f"{group_name:<6}{step:>6}  [跳过] {error}")
            continue
        print(f"{group_name:<6}{step:>6}"
              f"{move['x']:>+12d}{move['y']:>+12d}{move['z']:>+12d}")

    print("-" * 72)
    print("Δ = 参考照片回原点步数 - 当前照片回原点步数；"
          "正值表示沿该轴电机正方向移动。")
    if empty_groups:
        print(f"（以下文件夹没有照片，已跳过: {', '.join(empty_groups)}）")


def main() -> int:
    print(f"数据目录: {CAPTURES}")
    for axis in ("x", "y", "z"):
        test_axis(axis)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
