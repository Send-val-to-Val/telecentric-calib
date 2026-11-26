// -*- coding: utf-8 -*-
/*
 * C 接口实现：把裸指针图像转成 telecentric::Image 后调用 solve_steps。
 * 供 Python ctypes 使用。
 */

#include "c_api.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "solve_steps.hpp"

namespace {

// 固定缓冲区而不是 thread_local std::string：MinGW DLL 里带析构函数的
// thread_local 对象会在进程退出时崩溃（详见 solve_steps.cpp 的 tls_scratch）。
constexpr size_t kErrCap = 1024;
thread_local char g_last_error[kErrCap] = {0};

void set_error(const std::string& msg) {
    const size_t n = msg.size() < kErrCap - 1 ? msg.size() : kErrCap - 1;
    std::memcpy(g_last_error, msg.data(), n);
    g_last_error[n] = '\0';
}

// OpenCV BGR2GRAY 的 14 位定点系数
constexpr int R2Y = 4899;
constexpr int G2Y = 9617;
constexpr int B2Y = 1868;

bool to_image(const unsigned char* src, int w, int h, int step, int channels,
              telecentric::Image& out, std::string& err) {
    if (src == nullptr || w <= 0 || h <= 0) {
        err = "图像为空或尺寸非法";
        return false;
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        err = "只支持 1 / 3 / 4 通道图像";
        return false;
    }
    if (step < w * channels) {
        err = "行跨度 step 小于 width * channels";
        return false;
    }

    out.width = w;
    out.height = h;
    out.gray.resize(static_cast<size_t>(w) * h);

    for (int y = 0; y < h; ++y) {
        const unsigned char* s = src + static_cast<size_t>(y) * step;
        uint8_t* d = out.gray.data() + static_cast<size_t>(y) * w;
        if (channels == 1) {
            std::memcpy(d, s, static_cast<size_t>(w));
        } else {
            for (int x = 0; x < w; ++x) {
                const int b = s[static_cast<size_t>(x) * channels + 0];
                const int g = s[static_cast<size_t>(x) * channels + 1];
                const int r = s[static_cast<size_t>(x) * channels + 2];
                d[x] = static_cast<uint8_t>(
                    (r * R2Y + g * G2Y + b * B2Y + (1 << 13)) >> 14);
            }
        }
    }
    return true;
}

}  // namespace

extern "C" {

int tele_init(double x_mm, double y_mm, double z_mm) {
    g_last_error[0] = '\0';
    try {
        telecentric::init(x_mm, y_mm, z_mm);
        return 0;
    } catch (const std::invalid_argument& e) {
        set_error(e.what());
        return -2;
    }
}

int tele_solve_steps(const unsigned char* ll, int ll_w, int ll_h, int ll_step,
                     int ll_channels, const unsigned char* lr, int lr_w,
                     int lr_h, int lr_step, int lr_channels, int out_xyz[3]) {
    g_last_error[0] = '\0';
    if (out_xyz == nullptr) {
        set_error("out_xyz 为空");
        return -2;
    }

    telecentric::Image ill, ilr;
    std::string err;
    if (!to_image(ll, ll_w, ll_h, ll_step, ll_channels, ill, err) ||
        !to_image(lr, lr_w, lr_h, lr_step, lr_channels, ilr, err)) {
        set_error(err);
        return -2;
    }

    try {
        const telecentric::Steps s = telecentric::solve_steps(ill, ilr);
        out_xyz[0] = s.x;
        out_xyz[1] = s.y;
        out_xyz[2] = s.z;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("未知异常");
        return -1;
    }
}

const char* tele_last_error(void) { return g_last_error; }

void tele_reset_roi(void) { telecentric::reset_roi(); }

void tele_set_roi_size(int width, int height) {
    telecentric::set_roi_size(width, height);
}

void tele_set_kalman_enabled(int enabled) {
    telecentric::set_kalman_enabled(enabled != 0);
}

int tele_kalman_enabled(void) {
    return telecentric::kalman_enabled() ? 1 : 0;
}

void tele_reset_kalman(void) { telecentric::reset_kalman(); }

void tele_set_kalman_params(double meas_sigma_steps,
                            double accel_sigma_steps_per_frame2,
                            double gate_steps) {
    telecentric::set_kalman_params(meas_sigma_steps,
                                   accel_sigma_steps_per_frame2, gate_steps);
}

}  // extern "C"
