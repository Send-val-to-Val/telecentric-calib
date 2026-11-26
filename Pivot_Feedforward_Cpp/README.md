# 枢轴（RCM）前馈：C++ 版

与 Python 版 `pivot_feedforward.py` 数学一致的 C++ 实现：根据枢轴标定结果，
把偏航/俯仰轴步数换算成保持枢轴不动所需的三轴位置（步）。

本目录只有三个文件，无第三方依赖：

```
Pivot_Feedforward_Cpp/
├── pivot_feedforward.hpp   # 接口
├── pivot_feedforward.cpp   # 实现 + 标定常数
└── README.md
```

## 模型

全部计算在 LL 相机坐标系（mm）中：

```
板中心(枢轴)  P = t + R(yaw, pitch) · v
t             = 步数 · T          （T 为 3x3，每步的三轴位移）
R(yaw, pitch) = R_a(α·yaw) · R_b(β·pitch)
```

- 初始化：`P = t(x, y, z) + R(yaw, pitch) · v`
- 之后给定任意 yaw/pitch：`x, y, z = [P − R(yaw, pitch) · v] · T⁻¹`

杆向量 v、两轴方向 a/b、每步角度 α/β、矩阵 T 都来自枢轴标定
（`captures_axis/axis_calibration.json`，由 `calibrate_axis.py` 生成），
按项目惯例直接写死在 `pivot_feedforward.cpp` 的 `make_calibration()` 里。

当前参数：杆长 134.19 mm，偏航 512.1 步/°，俯仰 2087.9 步/°。

## 接口

```cpp
namespace pivot {

Calibration make_calibration();          // 默认标定参数

class Feedforward {
public:
    explicit Feedforward(const Calibration& c = make_calibration());

    void initialize(double x, double y, double z, double yaw, double pitch);
    bool initialized() const;

    Xyz   position(double yaw, double pitch) const;  // 三轴绝对位置（步）
    Steps rounded(double yaw, double pitch) const;   // 四舍六入 .5 取偶

    void   pivot_camera2(double out[3]) const;       // 初始化后的枢轴点
    double rod_length() const;

    const Calibration& calibration() const;
};

}  // namespace pivot
```

- 未 `initialize()` 就调用 `position()` / `rounded()` 会抛 `std::runtime_error`。
- 可在任意时刻重新 `initialize()`（例如重新对枢轴后）。
- 对象持有枢轴状态；控制回路里建议一个线程一个实例。

## 用法

```cpp
#include "pivot_feedforward.hpp"

int main() {
    pivot::Feedforward ff;

    // 上电/回零后，用当前位置初始化（步）
    ff.initialize(/*x=*/86.0, /*y=*/138.0, /*z=*/722.0,
                  /*yaw=*/0.0, /*pitch=*/0.0);

    // 之后的每个伺服周期：给定 yaw/pitch，得到三轴绝对位置
    const pivot::Xyz xyz = ff.position(/*yaw=*/100.0, /*pitch=*/100.0);
    // xyz.x / xyz.y / xyz.z，单位：步（浮点）

    const pivot::Steps cmd = ff.rounded(100.0, 100.0);   // 整步指令
    // cmd.x / cmd.y / cmd.z
}
```

编译（MinGW / g++）：

```bat
g++ -O2 -std=c++17 pivot_feedforward.cpp your_app.cpp -o your_app.exe
```

## 验证

与 Python 版逐点对比（4 组不同初始化 × yaw −300…300、pitch 0…200 共 1100 个姿态）：

| 项目 | 结果 |
|---|---|
| 三轴位置最大偏差 | **1.5e-10 步**（矩阵求逆的舍入差异） |
| 枢轴点最大偏差 | 1.4e-14 mm |
| 杆长 | 完全一致 |
| `rounded()` 整步指令 | 1100/1100 完全一致 |

## 注意事项

- 这是**前馈**，实际控制中应与视觉伺服反馈共同作用；标定残差约 0.11 mm
  （偏航档内约 0.011 mm，俯仰档之间 X/Y/Z 记录值本身有约 0.1 mm 的不一致）。
- yaw/pitch 的**零位不需要**与标定数据一致：`initialize()` 用当前位姿反算枢轴，
  常数零位差在一阶上抵消，残余是二阶项（零位差 ≤300 步时最大约 26 µm）。
  但步进方向/符号和每步角度必须与标定平台一致，否则是一阶大误差。
- X/Y/Z 的零位同样由初始化吸收；X/Y/Z 的每步位移和轴向必须与标定一致。
- 标定只覆盖 yaw ∈ [−300, 300]、pitch ∈ [0, 200] 步，超出后属于外推。
- 重新标定后，用新 `axis_calibration.json` 里的
  `yaw.axis_camera2 / yaw.rad_per_step`、`pitch.*`、
  `pivot.rod_vector_camera2_mm`、`translation_mapping.matrix_camera2_per_step`
  替换 `make_calibration()` 中的常数并重新编译。
