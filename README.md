# 远心相机 c2 / c3 标定程序

基于 OLE 2014 论文 *Telecentric stereo micro-vision system: Calibration method
and experiments*（`1-s2.0-S0143816614000220-main.pdf`）实现，用 **numpy** 写求解器，
用 **OpenCV** 识别标定板圆点。两个入口程序：

| 文件 | 用途 |
|---|---|
| `calibrate_telecentric.py` | **导入真实实验数据**，标定 c2/c3 |
| `calibrate_world.py` | **三轴平台运动数据 -> 世界坐标系标定**（本文件第 4.3 节） |
| `preprocess_captures.py` | **批量锐化 + 二值化** captures 图片（第 4.4 节） |
| `reconstruct_world.py` | **双相机像素 -> 自定义世界坐标**（读标定 JSON） |
| `selftest_telecentric.py` | **同一套算法的自检**（合成数据，已知真值） |
| `learn_telecentric.py` | **教育版**：逐步推导每一步数学，打印中间量（合成数据） |
| `telecentric_math_guide.pdf` | **数学讲义**：30 页 PDF，从点对推导 A、R、t，直到像素反算三维 |
| `telecentric_math_guide.tex` | 上述讲义的 LaTeX 源码（xelatex 编译） |
| `core.py` | 两个程序共用的算法核心（不要直接运行） |

两个入口程序完全独立运行，但共用 `core.py`，所以自检验证的就是真实标定所用的算法。

---

## 1. 环境

```
Python 3.10+
numpy
opencv-python
```

本机已验证：Python 3.12.7 / numpy 2.2.2 / OpenCV 4.13.0。

---

## 2. 先跑自检

```bash
cd C:\Users\jack2\Desktop\微视觉\telecentric_calib
python selftest_telecentric.py
```

预期最后输出：

```
自检汇总: 20/20 项通过
[PASS] 同一套算法能够从合成数据恢复真值。
```

自检包含三部分：

- **A 数值链**：合成 8 个位姿的 49 点对应，加 0.02 px 噪声，调用
  `core.solve_calibration`，比较 alpha/beta/gamma/k1/k2/R/t 与真值。
- **B 识别排序**：用 OpenCV 渲染带三角形标记的 7×7 圆点板，检查
  `detect_dots → find_triangle → order_board_points` 的排序是否正确。
- **C 端到端**：渲染 8 张图写入临时文件，调用与真实标定相同的
  `core.calibrate_camera`，从图像恢复真值。

常用参数：

```bash
python selftest_telecentric.py --no-image-test   # 只跑数值链
python selftest_telecentric.py --no-e2e          # 只跑 A、B
python selftest_telecentric.py --keep-rendered out_imgs   # 保留渲染图
```

---

## 2.5 教育版：逐步看数学

```bash
python learn_telecentric.py
```

它用与 `core.py` 相同的算法，但把标定链拆成 10 步，每一步先打印
推导、再打印数值中间量（H、G、L、Ks、符号候选、LM 迭代），最后与
真值对比。适合配合本 README 第 6 节阅读。

```bash
python learn_telecentric.py --noise 0      # 无噪声，看纯代数结果
python learn_telecentric.py --quiet        # 只打印结果，不打印教学卡片
```

`learn_telecentric.py` 只用合成数据，不会读写 `data/`；真实标定仍用
`calibrate_telecentric.py`。

---

## 2.6 数学讲义（PDF）

`telecentric_math_guide.pdf` 是配套的 30 页推导讲义，适合想彻底弄懂
公式来源时阅读。内容包括：

1. 远心投影模型与 3×4 内参矩阵 `A_tel`，`t_z`、主点等规范自由度；
2. 由 `(X,Y,1)^T ↔ (u,v,1)^T` 用仿射 DLT 求 H；
3. **由 H 解 A 的完整推导**：`det(Rs Rs^T - I)=0` → 秩 1 外积 →
   `[1,-x,-z,2y]·l = -w` → 回代 α、β、γ；
4. 由 `Ks=A^{-1}H` 求 R、t，第三列符号二义性，s1/s2 消歧，叉积补全 R；
5. LM 联合优化：完整模型、解析 Jacobian、Huber、列缩放、阻尼；
6. **像素反算三维**：去畸变、反投影直线、已知平面约束、双目三角测量；
7. 数值例子、退化条件、误差来源、单位换算、公式与 `core.py` 对照。

重新编译（修改 `.tex` 后）：

```bash
xelatex telecentric_math_guide.tex
xelatex telecentric_math_guide.tex
```

---

## 3. 准备真实数据

### 3.1 数据目录

默认读取：

```
telecentric_calib/
    data/
        c2/   c2_01.bmp, c2_02.bmp, ...
        c3/   c3_01.bmp, c3_02.bmp, ...
```

每个文件夹放**同一台相机**拍的全部标定图。也可以不改代码，用命令行指定：

```bash
python calibrate_telecentric.py ^
    --c2-dir D:\exp\c2 --c3-dir D:\exp\c3 ^
    --c2-pair s1 s2 --c3-pair s1 s2
```

### 3.2 拍摄要求（对应 `标定实验步骤.tex`）

- 相机固定不动，**移动标定板**。
- 标定板：7×7 圆点，间距 **125 µm**，1 mm 边框，角上有三角形标记。
- 至少 **4 张**，建议 15~25 张；板要绕相机的 x / y / z 三个轴都充分旋转
  （±10°~20°），不能只做面内旋转或只平移。
- 必须有一对 **s1 / s2**：**同一板姿态**，沿板法向（板 Z 轴）平移已知距离
  `Z_SHIFT_MM`（论文用 125 µm）。程序用这一对消歧旋转矩阵第三列的符号。
  - **符号约定**：`+0.125` 表示板沿自身 +Z（朝向镜头）移动；若位移台是把板
    **推离**相机，请填 `-0.125`。如果填反了，参考位姿的 `r33` 会变成正数，
    程序会打印警告。
  - 文件名里带 `s1`、`s2` 即可自动匹配（不区分大小写），例如
    `c2_s1.bmp`、`c2_s2.bmp`；
  - 找不到时退回第 1 张 / 最后 1 张，并打印警告。
- 双目标定还要求 c2/c3 的 s1 是**同一时刻、同一板位姿**（两台相机同时拍到），
  这样打印的 c2→c3 相对旋转才有物理意义。

### 3.3 配置

`calibrate_telecentric.py` 顶部有完整配置区，日常只需改路径和参数：

```python
C2_DIR = ...
C3_DIR = ...
C2_PAIR_NAMES = ("s1", "s2")
C3_PAIR_NAMES = ("s1", "s2")
BOARD_NX, BOARD_NY = 7, 7
PITCH_MM = 0.125
Z_SHIFT_MM = 0.125
PIXEL_SIZE_MM = 0.00375      # 3.75 µm 像元
PRINCIPAL_POINT = None       # 默认图像中心
```

注意：`PIXEL_SIZE_MM` 只用于把 alpha/beta 换算成**光学放大倍数**，
不参与标定求解。它必须和相机的真实像元尺寸一致，否则放大倍数会错。

---

## 4. 运行真实标定

```bash
cd C:\Users\jack2\Desktop\微视觉\telecentric_calib
python calibrate_telecentric.py
```

常用选项：

```bash
python calibrate_telecentric.py --only c2           # 只标定 c2
python calibrate_telecentric.py --debug-dir debug   # 保存每张图的识别标注
python calibrate_telecentric.py --json-out result.json
python calibrate_telecentric.py --no-json           # 不写 JSON
python calibrate_telecentric.py --quiet-lm          # 不打印 LM 每轮
python calibrate_telecentric.py --no-skip           # 坏图直接报错（默认跳过）
```

终端会依次打印：每张图的识别质量 → 线性内参 → 符号消歧结果 → LM
→ 内参矩阵、放大倍数、原点、畸变、旋转矩阵、重投影误差 → 双目相对位姿。

### 4.1 标定结果 JSON（自动保存）

每次标定成功后，程序自动把结果写到 `calibration_result.json`
（`--json-out` 改路径，`--no-json` 关闭）。结构如下：

```json
{
  "format_version": 1,
  "generated_at": "2026-11-01 18:30:00",
  "units": {
    "length": "mm",
    "pixel": "px",
    "alpha_beta_gamma": "px/mm",
    "angle": "deg"
  },
  "coordinate_system": {
    "world": "标定板坐标系（参考位姿 s1）...",
    "camera": "相机坐标系...",
    "R_ref": "3x3 旋转矩阵，世界(板) -> 相机，行优先",
    "t_ref_mm": "[tx, ty]，mm；tz 在正交模型下不可观测",
    "distortion": "像素制径向畸变..."
  },
  "cameras": {
    "c2": {
      "camera": "c2",
      "images": ["..."],
      "n_images": 13,
      "n_points_per_image": 49,
      "A": [[...], [...], [...]],
      "A_tel_3x4": [[...], ...],
      "alpha_px_per_mm": 524.75,
      "beta_px_per_mm": 527.52,
      "gamma_px_per_mm": 1.71,
      "k1_pixel": 1.3e-08,
      "k2_pixel": -4.0e-14,
      "u0": 512.0,
      "v0": 384.0,
      "R_ref": [[...], [...], [...]],
      "t_ref_mm": [0.246, 0.326],
      "pixel_size_mm": 0.00375,
      "magnification": {"m_u": 1.968, "m_v": 1.978},
      "pixel_axes_angle_deg": 90.186,
      "board_tilt_deg": 40.81,
      "reprojection": {"rms_px": 0.367, "...": "..."}
    },
    "c3": {"...": "..."}
  },
  "stereo": {
    "R_c2_to_c3": [[...], [...], [...]],
    "rotation_angle_deg": 12.34,
    "optical_axis_angle_deg": 12.30,
    "note": "仅当 c2/c3 的 s1 为同一板位姿时有物理意义"
  }
}
```

要点：

- **矩阵一律行优先、嵌套 list**，AI 可以直接映射到 C 结构体的 `float R[9]`；
- **单位为显式字段**，不需要猜；
- `R_ref` 是 **世界(板) → 相机** 的旋转；伺服若用相机 → 世界，需要转置；
- `pixel_axes_angle_deg` 是像元轴夹角（gamma 相关），`board_tilt_deg`
  是相机光轴与板法向的锐角；`stereo.optical_axis_angle_deg` 是两台相机
  光轴夹角；
- 质量不达标时，相机会带一个 `warnings` 数组（例如 s1/s2 符号质量偏差
  过大），装订程序可以先检查它再决定是否使用；
- 只有一台相机成功时，`stereo` 字段不出现。

常用命令：

```bash
python calibrate_telecentric.py                          # 默认写 calibration_result.json
python calibrate_telecentric.py --json-out D:\params\c2.json
python calibrate_telecentric.py --no-json
```

### 4.2 双相机像素 -> 自定义世界坐标

标定完成后，用 `reconstruct_world.py` 把两台相机的像素坐标反算成
自定义世界坐标：

```bash
python reconstruct_world.py 641.8 555.8 219.4 621.7
```

四个数依次是 LL 的 `(u2,v2)` 和 LR 的 `(u3,v3)`。默认读
`calibration_result.json`，并把 `c2` 当 LL、`c3` 当 LR。

世界坐标系：

```
原点 O = 相机主点 (u0,v0) 对应的三维点
z 轴   = LL 的平移方向 = 标定板 +Z（LL0 -> LL1）
x 轴   = 两相机光轴所在平面的法向 n_LL × n_LR，正交化后指向 LL -> LR
y 轴   = z × x
```

默认原点取 **LL 主光线与参考板平面 Z=0 的交点**，因此标定板平面就是
世界系的 `z=0` 平面。可选：

```bash
python reconstruct_world.py --origin lr-board ...   # LR 主光线与板平面的交点
python reconstruct_world.py --origin stereo   ...   # 两台相机主光线的最小二乘交点
python reconstruct_world.py --flip-z          ...   # z 轴反向
python reconstruct_world.py --json-out p.json ...   # 结果另存 JSON
```

输出会打印世界系的轴、两光轴夹角与最近距离、`x_raw` 正交化修正角，
以及反算点的板坐标、世界坐标和反投影误差。若标定 JSON 里 s1/s2 的
符号质量偏差 `> 0.3`，程序会警告：世界系的 x 轴（以及 `--origin stereo`
的原点）依赖光轴方向，这时需要确认 s1/s2 是否真的是“同姿态、只沿板 Z
平移”。默认的板平面原点只用 R 的前两行，对符号不敏感。

### 4.3 三轴平台世界坐标系标定（推荐）

`reconstruct_world.py` 的世界系靠“两相机光轴”构造，光轴不严格共面时误差会被
放大。`calibrate_world.py` 改用**平台真实运动**标定世界系：

- 原点 A：参考组/参考步里，靠近某台相机视野中心的**标定板实际圆点**，
  由 LL/LR 两张图反算出的三维点；
- x/y/z 轴：三个步进电机**每走 100 个电机步拍一张**，49 个圆点质心的
  移动方向；
- 比例：mm/电机步（程序用“拍摄序号 × 100”作拟合自变量，绝对尺度由
  标定板 0.125 mm 点距提供）。

#### 数据目录

每个轴一个文件夹，每个轴 5 组。每组每走 100 步拍一张，当前采集为
0..4 共 5 个位置（至少 2 张即可，程序按实际张数拟合）：

```
data/world_calib/
    x/
        g1/  LL/0.bmp 1.bmp ... 10.bmp
             LR/0.bmp 1.bmp ... 10.bmp
        g2/ ... g5/
    y/  g1/ ... g5/
    z/  g1/ ... g5/
```

也支持平铺：`x/g1/LL_0.bmp x/g1/LR_0.bmp ...`。文件名里的第一个整数当步号；
没有数字时按自然排序顺序当步号。

#### 配置

程序开头 `WorldCalibConfig` 就是预留的填空项，**拍完数据通常只需改三个
路径**（若每张照片之间不是走 100 步，再改 `motor_steps_per_capture`）：

```python
@dataclass
class WorldCalibConfig:
    x_dir: str = r"D:\data\world_calib\x"
    y_dir: str = r"D:\data\world_calib\y"
    z_dir: str = r"D:\data\world_calib\z"
    calib_json: str = "calibration_result.json"
    ll_key: str = "c2"          # 哪台相机当 LL
    lr_key: str = "c3"
    reference_axis: str = "x"    # 从哪个轴取参考点 A
    reference_group: str = ""    # "" = 该轴第一组
    reference_step = None        # None = 该组第一步
    motor_steps_per_capture: int = 100  # 相邻两张照片之间电机走的步数
    axis_signs: tuple = (1, 1, 1)  # 电机正方向与步号不一致时改 -1
```

#### 运行

```bash
python calibrate_world.py
python calibrate_world.py --x-dir D:\wc\x --y-dir D:\wc\y --z-dir D:\wc\z
python calibrate_world.py --reference-axis y --reference-step 5
python calibrate_world.py --axis-signs 1 -1 1
```

#### 输出 `world_calibration_result.json`

伺服程序只需要 `frame` 段：

```json
"frame": {
  "origin_camera_mm": [x, y, z],
  "camera_from_world_raw": [[...],[...],[...]],
  "world_from_camera_raw": [[...],[...],[...]],
  "camera_from_world_orthonormal": [[...],[...],[...]],
  "world_from_camera_orthonormal": [[...],[...],[...]],
  "world_from_camera_4x4_raw": [[...],...],
  "non_orthogonality_deg": {"xy": 0.02, "xz": 0.01, "yz": 0.03}
}
```

换算公式（`P_cam` 是 `reconstruct_board_point` 返回的相机标定板坐标系三维点）：

```
P_world = world_from_camera_raw @ (P_cam - origin_camera_mm)
```

- `camera_from_world_*` 的**列**是世界 x/y/z 轴在相机系中的方向；
- `raw` 版本严格对应电机真实方向（三轴可能有微小不正交），
  `orthonormal` 是最接近它的标准右手直角系；
- 两者差多少看 `non_orthogonality_deg` 和 `orthonormalization_correction_deg`。

JSON 还内嵌了 `cameras` 段（`alpha/beta/gamma/k1/k2/u0/v0/R_ref/t_ref_mm`）
和 `pixel_to_world_procedure` 三步说明，伺服程序**只读这一个文件**即可，
不必再单独读 `calibration_result.json`。

`axes` 段给出每轴 `step_mm_per_step`（**每个电机步**的位移，已按
`motor_steps_per_capture=100` 换算）、`step_mm_per_capture`（每张照片之间
的位移）、方向离散度；`quality.warnings`
列出排序 RMS、反投影、刚体拟合、板转角、步长重复性等超限项，装订前先检查。

#### 运行时：由两张图求回原点步数

`solve_steps.py` 把标定参数直接写死在程序开头的 `CALIBRATION` 结构体里
（内参、`R32/t32`、原点、`world_from_camera`、各轴 mm/电机步），运行时不
读取 JSON。重新标定后把该结构体换成新值即可。

作为库调用，输入 LL/LR 两台相机的 cv2 图像（numpy 数组，BGR 或灰度），
返回让标定板中心回到世界原点的三轴步数（整数，带正负）：

```python
import cv2
from solve_steps import solve_steps

steps = solve_steps(cv2.imread("LL.jpg"), cv2.imread("LR.jpg"))
# steps = {'x': ..., 'y': ..., 'z': ...}
```

首帧用全图识别，之后以上一帧板中心为中心裁剪 ROI（当前 `800×600`），
ROI 内识别失败会自动回退全图；LL/LR 两张图用线程池并行识别。切换位置
较远时可调用 `reset_roi()` 清空跟踪状态。

程序内部对两张图做 Otsu 二值化和 49 点识别，用质心（= 中心圆点）作为
标定板中心；LR 相机补上远心单目看不到的深度，再由 `CALIBRATION` 里的
`R32`、`world_from_camera` 和原点换算出世界坐标。最终步数
`= -P_world / step_mm_per_step`，以字典返回。

### 4.4 批量锐化 + 二值化

`preprocess_captures.py` 把 `captures/` 里的图片批量处理：

```
灰度 -> 局部背景归一化（去光照不均）
     -> 反锐化掩膜锐化
     -> Otsu 二值化
     -> 3x3 闭运算补掉反光白洞
```

```bash
python preprocess_captures.py                 # 输出到 captures_processed/
python preprocess_captures.py --inplace       # 覆盖原图（不推荐，二值图请用 PNG）
python preprocess_captures.py --amount 1.2 --sigma 1.2
python preprocess_captures.py --no-normalize  # 不做光照归一化
python preprocess_captures.py --no-close      # 不做闭运算
```

默认**不覆盖原图**，输出到 `captures_processed/`，目录结构与 `captures/`
一致，文件名后缀统一改成 `.png`（无损）。处理后把
`WorldCalibConfig` 的 `x_dir/y_dir/z_dir` 指到
`captures_processed/x` 等即可。

注意：二值化后只剩 0/255，`core.py` 的亚像素质心会损失一点精度。
原图识别正常时优先用灰度图；本脚本用于对比度低、光照不均时的抢救。

---

## 5. 输出怎么读

### 5.1 内参矩阵 A

```
A = [[alpha, gamma, 0],
     [0,     beta,  0],
     [0,     0,     1]]
```

单位 **pixel/mm**（因为标定板坐标用 mm）。论文/硕士论文的
`A_tel` 是 3×4 形式，第三列为 0、第四列为主点：

```
A_tel = [[alpha, gamma, 0, u0],
         [0,     beta,  0, v0],
         [0,     0,     0, 1 ]]
```

### 5.2 放大倍数

```
m_u = alpha * PIXEL_SIZE_MM
m_v = beta  * PIXEL_SIZE_MM
```

例如 alpha=525.61 px/mm、像元 3.75 µm → m=1.971。

### 5.3 原点位置

参考位姿 s1 下，板坐标原点 (0,0) 在相机系中的平移 `(tx,ty)`（mm），
以及它投影到图像的像素位置。远心模型下 `tz` 不可观测，不输出。

### 5.4 畸变系数

采用论文 Eq.(7) 的径向模型：

```
u~ = u0 + x*(1 + k1*r^2 + k2*r^4)
v~ = v0 + y*(1 + k1*r^2 + k2*r^4)
x = u-u0, y = v-v0, r^2 = x^2+y^2
```

程序同时打印两种单位：

- **像素制**：x/y/r 用 pixel，即程序内部优化使用的 k1/k2；
- **毫米制**：`k1_mm = k1_px / pixel_size^2`，`k2_mm = k2_px / pixel_size^4`，
  便于和论文中 ~1e-9 量级的系数对照。

### 5.5 旋转矩阵 R

参考位姿 s1 的**板坐标系 → 相机坐标系**旋转矩阵。相机的内参 R 不随图像变化；
其余每张图的 R 只是标定过程的中间量（见 `外参Ks说明.tex`）。

板坐标系的约定（`core.order_board_points`）：

- 原点：**三角形标记所在的那个网格角点**；
- 以图像上看到的顺时针四角为序，`+X` 指向原点的**逆时针下一个**角点，
  `+Y` 指向**顺时针下一个**角点；
- 该约定使板法向 Z 指向观察者，即参考位姿 `r33 < 0`。

三角形只固定了原点，方形板的 90° 旋转在几何上无法唯一确定；上述约定是
一个**明确的、对 c2/c3 一致的选择**，双目的相对旋转不受这个选择影响。

### 5.6 双目相对位姿

```
R_c2->c3 = R_c3 * R_c2^T
```

只有当 c2/c3 的 s1 是同一板位姿时才有物理意义（配置项
`ASSUME_COMMON_REFERENCE` / `--no-common-reference`）。

---

## 6. 算法流程（与论文对应）

1. **逐图仿射 DLT**：远心正交投影下平面映射是仿射的，
   `u=h11 X+h12 Y+h13`，`v=h21 X+h22 Y+h23`，H 最后一行 `(0,0,1)`。
2. **线性内参**：由 `det(Rs^T Rs - I)=0` 每图得到一个方程
   `[1,-x,-z,2y]·[l1,l2,l3,l4]^T = -w`，至少 4 张图堆叠最小二乘；
   回代 `beta=sqrt(l3)`、`alpha=sqrt((l2 l3-l4^2)/l3)`、`gamma=l4/beta`。
3. **外参初值**：`Ks=A^{-1}H`，`Rs=Ks[:2,:2]`，`t=Ks[:2,2]`。
4. **符号消歧**：由 Rs 正交性得 `|r13|,|r23|`；用 s1/s2 的已知 Z 位移
   `du=(alpha r13+gamma r23)Zd`、`dv=beta r23 Zd` 确定符号；
   其余图按与参考位姿第三列的连续性选符号。
5. **LM 联合优化**：自实现 numpy LM（解析 Jacobian、Huber 抗差、列缩放），
   优化 `alpha,beta,gamma,k1,k2` 和每图 `R,tx,ty`。
6. **重建 R**：平面 Z=0 只约束 R 的前两行，LM 后由正交性补齐第三列并统一符号。

---

## 7. 常见问题

**`单应拟合 RMS 超过阈值`**
某张图的点识别/排序错了。加 `--debug-dir debug` 看标注图；确认三角形
被正确识别，必要时用 `--order-override` 人工指定原点角：

```json
{
  "c2_05.bmp": 0,
  "c2_07.bmp": "TL"
}
```

值 `0..3` 是图像顺时针四角中的序号；`"TL"/"TR"/"BR"/"BL"` 是图像象限。

**`排序 RMS 超过阈值`**
通常是三角形没识别到、或原点角选错。看 debug 图。实拍板若有反光/污点，
可调 `--min-circularity`、`--dot-min-area`、`--dot-max-area`。

**`符号质量偏差 > 0.3`**
s1/s2 不是"同姿态、只沿板 Z 平移"。必须重拍这一对，或确认
`Z_SHIFT_MM` 填对。

**重投影 RMS > 0.5 px**
- 板的姿态变化不够（G 条件数会很大，程序会警告）；
- 圆点识别有错点（看 max 误差和 debug 图）；
- 畸变模型不够（可考虑增加切向畸变项）；
- 相机有振动/对焦变化，需重拍。

**远心 vs 针孔**
本程序只适用于**物方远心镜头**（正交投影）。普通针孔镜头请改用
张正友标定（OpenCV `calibrateCamera`）。
