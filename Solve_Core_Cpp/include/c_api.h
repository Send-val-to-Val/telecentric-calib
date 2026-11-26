// -*- coding: utf-8 -*-
/*
 * C 接口（供 Python ctypes / 其它语言调用）。
 *
 * 图像以裸指针传入：行主序、8 位、单通道灰度或 3/4 通道 BGR(A)，
 * 每行字节数为 step（可带填充）。3/4 通道按 OpenCV BGR2GRAY 的定点系数
 * 转成灰度。
 *
 * 返回值：0 成功；-1 解算异常（错误信息见 tele_last_error）；
 *         -2 参数非法。
 */

#pragma once

#ifdef _WIN32
#define TELE_API __declspec(dllexport)
#else
#define TELE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 设置锁定点的世界坐标 (mm)。传入 0,0,0 恢复标定原点。
TELE_API int tele_init(double x_mm, double y_mm, double z_mm);

TELE_API int tele_solve_steps(const unsigned char* ll, int ll_w, int ll_h,
                              int ll_step, int ll_channels,
                              const unsigned char* lr, int lr_w, int lr_h,
                              int lr_step, int lr_channels,
                              int out_xyz[3]);

// 最近一次失败的错误信息（UTF-8，按线程保存）。
TELE_API const char* tele_last_error(void);

TELE_API void tele_reset_roi(void);
TELE_API void tele_set_roi_size(int width, int height);

TELE_API void tele_set_kalman_enabled(int enabled);
TELE_API int tele_kalman_enabled(void);
TELE_API void tele_reset_kalman(void);
TELE_API void tele_set_kalman_params(double meas_sigma_steps,
                                     double accel_sigma_steps_per_frame2,
                                     double gate_steps);

#ifdef __cplusplus
}
#endif
