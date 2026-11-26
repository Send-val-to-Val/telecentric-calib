// -*- coding: utf-8 -*-
/*
 * 五自由度平台枢轴（RCM）前馈：偏航/俯仰步数 -> 三轴位置（步）
 *
 * 与 Python 版 pivot_feedforward.py 数学一致，所有计算在 LL 相机坐标系中：
 *
 *   板中心(枢轴)  P = t + R(yaw, pitch) · v
 *   t             = 步数 · T          （T 为 3x3，每步的三轴位移）
 *   R(yaw, pitch) = R_a(α·yaw) · R_b(β·pitch)
 *
 * 初始化时由当前 X/Y/Z、yaw、pitch 反算枢轴：
 *
 *   P = t(x, y, z) + R(yaw, pitch) · v
 *
 * 之后给定任意 yaw/pitch，解出保持 P 不动所需的三轴位置：
 *
 *   x, y, z = [P - R(yaw, pitch) · v] · T⁻¹
 *
 * 标定常数（杆向量、两轴方向、每步角度、T 矩阵）来自
 * captures_axis/axis_calibration.json，按项目惯例直接写死在
 * pivot_feedforward.cpp 的 make_calibration() 中；重新标定后替换即可。
 */

#pragma once

namespace pivot {

// 一套完整的枢轴前馈参数（全部为 LL 相机坐标系，单位 mm / rad）
struct Calibration {
    double yaw_axis[3];          // 偏航轴单位向量
    double pitch_axis[3];        // 俯仰轴单位向量
    double yaw_rad_per_step;     // 偏航每步角度
    double pitch_rad_per_step;   // 俯仰每步角度
    double rod_vector[3];        // 平台旋转中心 -> 板中心（枢轴）
    double translation[3][3];    // 步数 -> mm，第 k 行 = 第 k 轴的每步位移
};

// 由 captures_axis/axis_calibration.json 得到的默认参数
Calibration make_calibration();

struct Xyz {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Steps {
    int x = 0;
    int y = 0;
    int z = 0;
};

class Feedforward {
public:
    explicit Feedforward(const Calibration& calibration = make_calibration());

    // 用当前三轴位置和角度初始化，反算枢轴点。可随时重新调用。
    void initialize(double x, double y, double z, double yaw, double pitch);

    bool initialized() const { return initialized_; }

    // 给定 yaw/pitch，返回三轴绝对位置（步，浮点）
    Xyz position(double yaw, double pitch) const;

    // 同上，四舍六入 .5 取偶（与 Python round() 一致）
    Steps rounded(double yaw, double pitch) const;

    // 初始化后枢轴点在相机系中的坐标（mm）
    void pivot_camera2(double out[3]) const;

    double rod_length() const;

    const Calibration& calibration() const { return calib_; }

private:
    void rotation(double yaw, double pitch, double R[9]) const;

    Calibration calib_;
    double translation_inv_[3][3];
    double pivot_[3] = {0.0, 0.0, 0.0};
    bool initialized_ = false;
};

}  // namespace pivot
