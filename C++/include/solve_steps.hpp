// -*- coding: utf-8 -*-
/*
 * 三轴平台回原点步数解算（C++ 版）
 * ============================================================================
 *
 * 输入两台远心相机同时拍摄的标定板图像（8 位灰度图），输出让标定板中心
 * 回到世界原点所需的三轴步进电机步数（带正负）。
 *
 * 与 solve_steps.py 的算法一致：
 *   1. Otsu 二值化（明/暗两种极性）→ 3x3 闭运算 → 连通域统计；
 *   2. 按面积、长宽比筛出圆点候选，按规则 7x7 网格 RMS 选最优；
 *   3. 灰度质心亚像素修正；
 *   4. 用相机内参把像素质心换成相机坐标；
 *   5. 双目联立求三维坐标，再变换到世界系，换算成回原点步数。
 *
 * 性能：
 *   * ROI 跟踪：以后一帧上一帧的板中心裁剪 800x600 窗口；
 *   * OpenMP 多线程：两台相机 x 两种极性 = 4 个任务并行；
 *   * 连通域用行程编码 + 并查集，避免逐像素泛洪。
 */

#pragma once

#include <cstdint>
#include <vector>

namespace telecentric {

// 8 位灰度图，行优先连续存储。
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> gray;      // width * height

    bool empty() const { return width <= 0 || height <= 0 || gray.empty(); }
    uint8_t* row(int y) { return gray.data() + static_cast<size_t>(y) * width; }
    const uint8_t* row(int y) const {
        return gray.data() + static_cast<size_t>(y) * width;
    }
};

// 回原点所需的电机步数（带正负）。
struct Steps {
    int x = 0;
    int y = 0;
    int z = 0;
};

// 单台远心相机内参。
struct CameraParams {
    double alpha = 0.0;     // px/mm
    double beta = 0.0;      // px/mm
    double gamma = 0.0;     // px/mm
    double k1 = 0.0;        // 径向畸变（像素单位）
    double k2 = 0.0;
    double u0 = 0.0;        // 主点，px
    double v0 = 0.0;
};

// 一整套解算参数（对应 solve_steps.py 里的 CALIBRATION）。
struct Calibration {
    int board_nx = 7;
    int board_ny = 7;
    double pitch_mm = 0.125;

    CameraParams ll_camera;     // c2
    CameraParams lr_camera;     // c3

    double R32[3][3] = {};              // P_c3 = R32 * P_c2 + t32
    double t32_mm[3] = {};
    double origin_camera_mm[3] = {};    // 世界原点在相机 2 系中的位置
    double world_from_camera[3][3] = {};
    double step_mm_per_step[3] = {};    // x / y / z 每步位移，mm
};

// 默认（写死）的标定参数。
const Calibration& calibration();

// 锁定点采用相对原标定原点的世界系 mm。每次装定会清空旧目标的滤波状态。
void init(double x_mm, double y_mm, double z_mm);
inline void init() { init(0.0, 0.0, 0.0); }

/*
 * 输入 LL / LR 两台相机的灰度图，返回到当前锁定点所需的三轴步数，默认回原点。
 * 图像要求非空；识别失败时抛出 std::runtime_error。
 * 线程安全：内部 ROI 状态有互斥保护，可从多个线程调用。
 */
Steps solve_steps(const Image& ll, const Image& lr,
                  const Calibration& calib = calibration());

// 清空 ROI 跟踪状态，下一次调用重新用全图识别。
void reset_roi();

// 修改 ROI 窗口尺寸（默认 800 x 600 像素）。
void set_roi_size(int width, int height);

// ---------------------------------------------------------------------------
// 时序卡尔曼滤波
// ---------------------------------------------------------------------------
// 伺服闭环每调用一次 solve_steps 视为一帧，对 x / y / z 各跑一个
// “位置 + 速度”匀速模型卡尔曼滤波器，再四舍五入成步数输出。
// 残差超过门限（机动检测）时直接以本帧测量值重新初始化，保证大幅运动
// 时没有滞后；稳态时的测量抖动会被抑制。
//
// 默认开启。每次切换开关都会清空滤波状态。

void set_kalman_enabled(bool enabled);
bool kalman_enabled();

// 清空滤波状态：换标定板、换相机、暂停后恢复，或更换标定参数时调用。
// 下一次解算的测量值直接作为初值。
void reset_kalman();

// 参数（默认：meas_sigma_steps=1、accel_sigma=2、gate_steps=8）
//   meas_sigma_steps  单帧测量噪声标准差（步）
//   accel_sigma_per_frame2  每帧加速度噪声标准差（步/帧^2），越大越跟手
//   gate_steps        机动检测门限（步），残差超过它就重新初始化
void set_kalman_params(double meas_sigma_steps,
                       double accel_sigma_steps_per_frame2,
                       double gate_steps);

}  // namespace telecentric
