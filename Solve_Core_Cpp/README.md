# solve_core_cpp：solve_steps C++ 核心

与 Python 版 `solve_steps.py` 算法一致的 C++ 求解器，本目录自包含：
C++ 源码、C / C++ 接口、Python 封装、编译与打包脚本全部在一起。

输入两台远心相机（LL / LR）的灰度图，输出让标定板中心到达当前锁定点所需的
x / y / z 电机步数（带正负）。锁定点使用世界坐标（mm），默认位于标定原点。

标定参数直接写成结构体硬编码在 `src/solve_steps.cpp` 中（`make_calibration()`），
运行时不读取 JSON，也不从路径加载图像。

## 目录结构

```
Solve_Core_Cpp/
├── include/
│   ├── solve_steps.hpp   # C++ 对外接口
│   ├── c_api.h           # C 接口（供 Python ctypes / 其它语言调用）
│   └── image_io.hpp      # 图像解码（WIC，支持中文路径）
├── src/
│   ├── solve_steps.cpp   # 检测 + 亚像素 + 双目解算
│   ├── c_api.cpp         # C 接口实现（裸指针图像 -> Image）
│   ├── image_io.cpp      # WIC 解码 -> 灰度（OpenCV BGR2GRAY 定点系数）
│   └── test_captures.cpp # 用 captures/ 数据验证 + 测速
├── solve_steps_cpp/      # Python 包（__init__.py，wheel 内附带 DLL）
├── examples/
│   ├── python_example.py # Python 最小调用示例
│   └── cpp_example.cpp   # C++ 最小调用示例
├── setup.py, pyproject.toml   # wheel 打包配置
├── build.bat / build.sh       # 编译 test_captures.exe + telecentric.dll
├── build_wheel.bat / .sh      # 编译 DLL + 打包 wheel
├── bin/                  # 编译产物（test_captures.exe、telecentric.dll）
├── dist/                 # 生成的 .whl
└── README.md
```

## 编译

```bat
build.bat
```

或 Git Bash：

```bash
./build.sh
```

编译器：MinGW g++ 8.1.0（`-O3 -march=native -std=c++17 -fopenmp -static`）。
不依赖 OpenCV；图像解码用 Windows Imaging Component。
脚本同时生成 `bin/test_captures.exe` 和 `bin/telecentric.dll`
（OpenMP / libstdc++ 静态链接，DLL 只依赖系统库）。

编译 `examples/cpp_example.cpp`：

```bat
g++ -O3 -std=c++17 -fopenmp -static -Iinclude ^
  examples\cpp_example.cpp src\solve_steps.cpp src\image_io.cpp ^
  -o bin\cpp_example.exe -lwindowscodecs -lole32 -luuid -lshell32
```

## Python 调用

本目录的 `solve_steps_cpp/` 包用 ctypes 加载 `bin/telecentric.dll`，
调用方式与原 `solve_steps.py` 完全相同：

```python
import cv2
from solve_steps_cpp import init, solve_steps

init()  # 标定原点，可在两次 solve_steps 之间重新 init(x_mm, y_mm, z_mm)

img_ll = cv2.imread("LL.jpg")      # BGR 或灰度均可
img_lr = cv2.imread("LR.jpg")
steps = solve_steps(img_ll, img_lr)
# steps = {'x': -199, 'y': -3, 'z': -9}
```

- 输入：`(h,w)`、`(h,w,1)`、`(h,w,3)`、`(h,w,4)` 的 uint8 数组，彩色按 BGR
  顺序（OpenCV 约定）；非连续内存自动整理。
- **黑白相机直接传 `(h,w)` 灰度图即可，不会做 BGR→灰度**，DLL 内只做一次
  逐行 memcpy。`cv2.imread(path, cv2.IMREAD_GRAYSCALE)` 读图，或把相机 SDK 的
  Mono8 缓冲 `np.frombuffer(..., np.uint8).reshape(h, w)` 传进来，零额外转换。
- 输出为当前位置到当前目标的三轴带符号位移步数。目标默认为标定原点。
- `init()` 恢复原点，`init(x_mm, y_mm, z_mm)` 或 `init((x_mm, y_mm, z_mm))` 传入相对标定原点的绝对世界坐标（mm）。同一 DLL 的调用共享目标，切换时清空旧目标的卡尔曼历史，下一次解算即生效。
- C 接口使用 `tele_init(x_mm, y_mm, z_mm)`；C++ 接口使用 `telecentric::init(x_mm, y_mm, z_mm)`。
- 识别失败抛 `RuntimeError`，参数不合法抛 `ValueError`。
- DLL 查找顺序：环境变量 `TELECENTRIC_DLL` → 本目录 `bin/telecentric.dll`
  → 包内的 `telecentric.dll`（wheel 安装后的位置）。
- 其它接口：`reset_roi()`、`set_roi_size(w, h)`、`set_kalman_enabled()`、
  `kalman_enabled()`、`reset_kalman()`、`set_kalman_params()`、`library_path()`。

ROI 和卡尔曼状态跨调用保存（伺服逐帧控制正是要这个效果）；处理互相独立的
照片时，每对之前调一次 `reset_kalman()`。

验证：captures 的 16 对照片中 14 对与 `solve_steps.py` 输出完全一致，
其余 2 处差 1 步（见下表）；BGR 与灰度输入结果逐位一致。
1024×768 图像实测：灰度输入约 1.3–1.6 ms/对，BGR 输入（需转灰度）
约 2.2–2.6 ms/对，因此黑白相机建议直接传灰度图。

### 打包成 wheel

```bat
build_wheel.bat        :: 或 bash build_wheel.sh
```

脚本会先编译 C++ DLL，再生成
`dist/solve_steps_cpp-1.1.0-py3-none-win_amd64.whl`（约 250 KB，DLL 已打进包里，
目标机器不需要 C++ 编译器）。

```bat
pip install dist\solve_steps_cpp-1.1.0-py3-none-win_amd64.whl
```

```python
from solve_steps_cpp import solve_steps   # 用法同上，DLL 随包加载
```

- 标签 `py3-none-win_amd64`：DLL 通过 ctypes 调用，与 Python 版本无关，
  只要求 64 位 Windows；唯一依赖是 `numpy`。
- DLL 用 `-march=x86-64`（仅 SSE2）编译，任何 64 位 x86 CPU 都能运行，
  不受对方机器是否支持 AVX2 影响；本机测速用的 `test_captures.exe`
  仍用 `-march=native`。
- 想在源码树里改 C++ 后立即生效，直接重新运行本目录的 `build.bat` 即可：
  导入时优先使用 `bin/telecentric.dll`，其次是包内的副本。

## C++ 接口

```cpp
#include "solve_steps.hpp"

telecentric::Image ll, lr;   // width, height, gray（连续单通道）
telecentric::init();        // 选择标定原点，可改为 init(x_mm, y_mm, z_mm)
telecentric::Steps s = telecentric::solve_steps(ll, lr);
// s.x / s.y / s.z：到达锁定点所需的步数（带正负）

telecentric::reset_roi();            // 相机/标定板可能大幅移动时清空 ROI
telecentric::set_roi_size(800, 600); // 修改 ROI 尺寸（默认 800x600）
```

- `Image.gray` 为行优先连续存放的灰度图，与 `cv2.cvtColor(..., COLOR_BGR2GRAY)` 结果一致。
- 识别失败时抛出 `std::runtime_error`。
- 需要 OpenMP（4 线程团队）；线程数随 `OMP_NUM_THREADS` 自动缩减，不会超过 CPU 核数。
- 从文件加载图像可用 `telecentric::load_image_utf8(path)`（UTF-8 路径）。
- 完整示例见 `examples/cpp_example.cpp`。

### C 接口（供 ctypes / 其它语言）

`include/c_api.h` 导出纯 C 符号，图像以裸指针传入（行主序、8 位、单通道灰度
或 3/4 通道 BGR(A)，`step` 为每行字节数）：

```c
int tele_solve_steps(const unsigned char* ll, int ll_w, int ll_h,
                     int ll_step, int ll_channels,
                     const unsigned char* lr, int lr_w, int lr_h,
                     int lr_step, int lr_channels, int out_xyz[3]);

const char* tele_last_error(void);              // UTF-8 错误信息，按线程保存
void tele_reset_roi(void);
void tele_set_roi_size(int width, int height);
void tele_set_kalman_enabled(int enabled);
int  tele_kalman_enabled(void);
void tele_reset_kalman(void);
void tele_set_kalman_params(double meas_sigma_steps,
                            double accel_sigma_steps_per_frame2,
                            double gate_steps);
```

返回 0 成功；−1 解算异常（信息见 `tele_last_error`）；−2 参数非法。
Python 包 `solve_steps_cpp` 就是基于这套 C 接口。

### 时序卡尔曼滤波

对 x / y / z 各跑一个“位置 + 速度”匀速模型卡尔曼滤波器（dt = 1 帧），
滤波后的连续步数再四舍五入输出。**默认开启。**

```cpp
telecentric::set_kalman_enabled(false);   // 关闭（返回单帧原始值）
telecentric::reset_kalman();              // 清空状态，下一帧重新初始化
telecentric::set_kalman_params(2.0, 0.5, 8.0);
//  测量噪声 σ（步）、每帧加速度噪声 σ（步/帧²）、机动检测门限（步）
```

- **机动检测**：残差超过 `max(gate, 4√S)` 时直接以本帧测量值重新初始化，
  所以大幅运动（例如一个拍照周期内的 100 步）不会产生滞后，稳态时才平滑。
- 默认参数：测量噪声 σ=2 步、加速度 σ=0.5 步/帧²、门限 8 步。
  调小加速度噪声 → 更平滑但跟随变慢；调大 → 更跟手。
- 换标定板/相机、暂停后恢复、更换标定参数时请调用 `reset_kalman()`，
  避免旧状态把第一帧拉偏。

注意：`test_captures` 里 `captures/` 的每张照片都是**独立测量**（不是伺服时序），
所以验证程序在每张照片前调用 `reset_kalman()`，输出与 test.py 完全可比。

## 算法流程

1. **ROI**：按上一次识别到的标定板中心取 800×600 窗口（冷启动用全图）。
2. **检测**（两台相机 × 深/浅两种极性，共 4 个并行任务）：
   5×5 高斯模糊（sigma=1.1，定点整数实现）→ Otsu 二值化 → 3×3 闭运算 →
   连通域（RLE + 并查集）→ 按面积/长短轴比筛圆点 → 选 49 个点 →
   网格打分（凸包 + 四边形 + 单应性贪婪匹配 RMS）。
   宽松条件选出的网格 RMS ≥1.5 px 时，再按圆度 0.55/0.65/0.75/0.85
   多阈值重选（Crofton 周长），取 RMS 最小的一组，用于粘连/杂点场景。
3. **ROI 内失败自动回退全图重检测**（同一并行区域内完成，避免重建线程团队）。
4. **亚像素修正**：以灰度加权质心修正 49 个圆心，再按相机模型转到 `(Xc, Yc)`。
5. **双目联立**：`P_c3 = R32·P_c2 + t32`，4 个方程最小二乘解 3 个未知量。
6. **世界坐标**：`P_world = W·(P_cam2 - origin)`，`steps = round(-P_world / step_mm_per_step)`。

## 验证（与 test.py 对比）

`bin/test_captures.exe` 遍历 `captures/`，按每个轴文件夹的 g1 step0 为参考，
输出每张照片的 xyz 相对位移（步）。加 `--raw` 打印原始回原点步数。

| 轴 | test.py | C++ |
|----|---------|-----|
| x  | (+99,+4,+18) (+200,+6,+13) (+300,+6,+11) (+400,+1,+7) | 完全一致 |
| y  | (+3,+106,+9) (+5,+206,+14) (+2,+306,+5) (+2,+404,+4) (+2,+501,+4) | 完全一致 |
| z  | (−1,0,+108) (−2,+1,+212) (−2,0,+307) (+1,0,+400) | (−1,0,+109) (−3,+1,+213) (−2,0,+308) (+1,0,+401) |

16 张照片的原始回原点步数中，14 张与 Python 完全相同；z/g1 step0 的 z 值差 1 步
（−155 vs −156），z/g1 step2 的 x 值差 1 步（−393 vs −394）。
1 步 ≈ x 0.196 µm / y 0.199 µm / z 0.0876 µm，属于圆心亚像素估计的舍入差异
（C++ 用矩，Python 用拟合椭圆），不影响运动控制。

## 速度（i9-13900H，20 逻辑核，图像已预载）

`bin/test_captures.exe` 的测速结果（QPC 计时，20 轮 × 16 对）：

| 项目 | 时间 |
|------|------|
| 解算一对照（ROI 命中） | 平均 **1.2–1.8 ms**（随笔记本当前频率波动），最快约 1.0 ms |
| 冷启动（全图识别） | 约 2 ms |
| 图像解码（JPG → 灰度） | 约 5.6–7 ms/对 |
| Python 调用 DLL（灰度输入） | 约 1.3–1.6 ms/对 |
| Python 调用 DLL（BGR 输入，需转灰度） | 约 2.2–2.6 ms/对 |
| Python 版（同机参考） | 约 21–29 ms/对 |

单对解算约比 Python 版快 **15–20 倍**。线程数缩放（同一台机器）：
1 线程约 3.4 ms，2 线程约 1.9 ms，4 线程约 1.2–1.8 ms。
卡尔曼滤波本身只增加几十纳秒（3 个 2 状态滤波器）。

### 滤波效果（`test_captures` 输出）

同一姿态、每帧随机亚像素位移 ±0.4 px（模拟伺服振动），100 帧统计后 70 帧：

| 轴 | 原始 σ(步) | 滤波后 σ(步) | 原始跳变 | 滤波后跳变 |
|----|-----------|-------------|---------|-----------|
| x | 0.89 | 0.52 | 46 | 26 |
| y | 1.26 | 0.78 | 49 | 36 |
| z | 2.62 | 1.53 | 58 | 50 |

输出抖动降低约 40%，控制端看到的步数跳变明显减少。

## 性能相关的实现要点

- 全部检测、重试、亚像素修正在**同一个固定 4 线程并行区域**内完成：
  libgomp 在 `num_threads` 变化时会重建线程团队（Windows 上约 1 ms），
  早期分成多个并行区域的写法因此慢了近一倍。
- 高斯模糊、二值化、形态学、阈值比较全部用 SSE2 整数运算；
  除以 127 用 `mulhi + 余数修正` 精确实现，结果与浮点参考差 ≤1 灰度级。
- 连通域用行程编码（RLE）+ 并查集，代替逐像素 BFS。
- Otsu 直方图 4 路展开，打断 `++hist[p[i]]` 的依赖链。
- 圆度 = 4πA/P²，周长用 Crofton 估计：在候选包围盒的局部掩膜上扫 2×2 块，
  `P = n2a + √2·n3`（无孔实心形状与 OpenCV `arcLength` 完全一致）。
  局部掩膜避免了大块背景的逐像素标签图。
- 多阈值圆度扫描是"兜底"：宽松结果 RMS 已经 <1.5 px 时直接采用，
  保持与旧版/已验证结果一致；只有分数差时才启用 4 档扫描。
- 所有工作缓冲区 `thread_local` 复用，避免重复分配。缓冲区用 trivial 的
  每线程指针持有（`tls_scratch`），不直接声明带析构函数的 `thread_local`
  对象：MinGW 生成的 DLL 会为其注册 emutls 析构，进程正常退出时与 Python
  关闭顺序冲突导致 SIGSEGV（16×16 的 `thread_local std::vector` 即可复现）。
- 网格打分两趟枚举四边形，不保存中间候选。

## 备注

- 每个电机的 100 步对应一次拍照，`step_mm_per_step` 为单个电机步的位移。
- 标定参数需与 `world_calibration_result.json` 保持一致；若重新标定，
  修改 `make_calibration()` 中的常量后重新编译。
