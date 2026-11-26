# 五自由度平台枢轴（RCM）标定复核

2026-11-24 重新运行原版 `calibrate_axis.py`，结果、原图反算空间点三维图
和原程序备份都放在本目录。

## 关键结果

| 项目 | 结果 |
|---|---|
| 杆长 \|v\| | **134.194 ± 7.794 mm** |
| 偏航 1380_1 | 0.0019527 °/步（**512.12 步/°**，184364 步/圈） |
| 俯仰 1380_2 | 0.0004789 °/步（**2087.92 步/°**，751651 步/圈） |
| 俯仰-偏航轴夹角 | **95.229°** |
| 枢轴残差 RMS | **0.1102 mm**（max 0.1454） |
| 仅 pitch=0 姿态 | 123.83 mm，RMS 0.0114 mm |
| 角度拟合 RMS | 0.0110° |
| 板平面拟合 RMS | 平均 1.22 μm，最大 1.26 μm |
| 双目重投影残差 | 10.2 μm |
| 板中心散布 RMS（相机系） | 5.8 μm |
| 板中心均值（世界系） | [−6.14, −8.67, −0.40] μm |
| 板中心散布 RMS（世界系） | 5.74 μm |

## 精度问题的线索

- 板中心在 LL 相机坐标系里的散布只有 **5.8 μm**，而枢轴模型残差是
  **0.110 mm**。说明 49 点检测、双目重建和平面拟合不是主要误差源；
  残差主要来自不同俯仰档下 **X/Y/Z 步数换算的平移补偿不一致**。
- 仅用 pitch=0 的 7 个姿态得到杆长 **123.83 mm**，与全局 **134.19 mm**
  相差约 10.4 mm，说明 **Z 轴每步位移/轴向（或俯仰档的 Z 补偿）**
  很可能与先前标定不一致，是下一步需要重新标定的重点。

## 文件

| 文件 | 说明 |
|---|---|
| `axis_calibration_result.json` | 本次运行的完整标定结果（原程序输出） |
| `calibration_summary.json` | 关键结果 + 误差 + 21 个姿态明细 |
| `calibration_summary.txt` | 人读版摘要 |
| `spatial_points.csv` | 21 姿态 × 49 点 = 1029 个反算空间点（mm） |
| `board_centers.csv` | 每个姿态的板中心、平面 RMS、枢轴残差 |
| `spatial_points_3d.png` | 仅 21 个板中心，世界坐标系，等轴测（μm） |
| `spatial_points_3d_all.png` | 21 姿态 × 49 点的全部空间点（相机系，等轴测） |
| `platform_points.csv` | 21 个姿态的平移平台参考点（步数 → 世界系 mm） |
| `platform_points_3d.png` | 平移平台参考点的等轴测三维图（世界系，mm） |
| `run_log.txt` | 原版 `calibrate_axis.py` 的运行输出 |
| `run_analysis_log.txt` | 整理/绘图脚本的输出 |
| `analyze_spatial_points.py` | 反算空间点、汇总结果、画三维图（本目录新增） |
| `backup/calibrate_axis_原版.py` | 原版标定程序的完整备份 |
| `backup/axis_calibration_原结果.json` | 重新运行前的旧结果备份 |

三维图说明：

- `spatial_points_3d.png`（主图）只保留 **21 个板中心**，按世界坐标系
  `P_world = W·(P_cam2 − origin)`（与 `solve_steps` 一致）换算成 μm 后
  画等轴测图，视图以板中心均值为中心。颜色表示偏航步数，标记形状区分
  pitch 档（0/100/200 步），黑色 × 为世界原点；偏离均值超过 2.5 倍
  散布 RMS 的姿态会标出文件夹编号和 yaw/pitch，便于回溯。
- `spatial_points_3d_all.png` 是全部 1029 个空间点（每姿态 7×7 网格连线，
  相机系），用于看各块标定板的空间朝向。
- `platform_points_3d.png` 是每个姿态的**平移平台参考点**：用 data.json 的
  X/Y/Z 步数乘以 `world_calibration_result.json` 里各轴的
  `step_mm_per_step`（并考虑 `axis_signs`）得到，单位 mm，世界坐标系。
  与板中心图对照可以看出：平台参考点在毫米级范围内移动，而板中心被
  枢轴约束在 ±20 μm 内。

## 复现

需要上级目录的 `captures_axis/`、`world_calibration_result.json` 和
`solve_steps.py`。

```bat
cd ..
python calibrate_axis.py
cp captures_axis/axis_calibration.json 枢轴标定/axis_calibration_result.json
cd 枢轴标定
python analyze_spatial_points.py
```

`analyze_spatial_points.py` 直接 import 上级目录的原版 `calibrate_axis.py`，
复用其中的检测、编号、立体重建和平面拟合函数，保证与标定程序完全同一套流程。
