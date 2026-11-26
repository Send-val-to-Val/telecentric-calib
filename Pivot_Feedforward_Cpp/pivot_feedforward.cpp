// -*- coding: utf-8 -*-
#include "pivot_feedforward.hpp"

#include <cmath>
#include <stdexcept>

namespace pivot {
namespace {

void mat_mul(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[3 * i + j] = A[3 * i + 0] * B[0 + j] +
                           A[3 * i + 1] * B[3 + j] +
                           A[3 * i + 2] * B[6 + j];
        }
    }
}

void mat_vec(const double R[9], const double v[3], double out[3]) {
    for (int i = 0; i < 3; ++i) {
        out[i] = R[3 * i + 0] * v[0] + R[3 * i + 1] * v[1] +
                 R[3 * i + 2] * v[2];
    }
}

// Rodrigues：旋转向量 -> 3x3 旋转矩阵（行优先）
void rodrigues(const double w[3], double R[9]) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1e-15) {
        for (int i = 0; i < 9; ++i) R[i] = (i % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    const double kx = w[0] / th, ky = w[1] / th, kz = w[2] / th;
    const double s = std::sin(th), c = 1.0 - std::cos(th);
    const double K[9] = {0.0, -kz, ky,
                         kz, 0.0, -kx,
                         -ky, kx, 0.0};
    double K2[9];
    mat_mul(K, K, K2);
    for (int i = 0; i < 9; ++i) {
        R[i] = ((i % 4 == 0) ? 1.0 : 0.0) + s * K[i] + c * K2[i];
    }
}

bool invert3(const double M[3][3], double out[3][3]) {
    const double a = M[0][0], b = M[0][1], c = M[0][2];
    const double d = M[1][0], e = M[1][1], f = M[1][2];
    const double g = M[2][0], h = M[2][1], i = M[2][2];
    const double A = e * i - f * h;
    const double B = -(d * i - f * g);
    const double C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    if (std::abs(det) < 1e-18) return false;
    const double inv = 1.0 / det;
    out[0][0] = A * inv;
    out[0][1] = (c * h - b * i) * inv;
    out[0][2] = (b * f - c * e) * inv;
    out[1][0] = B * inv;
    out[1][1] = (a * i - c * g) * inv;
    out[1][2] = (c * d - a * f) * inv;
    out[2][0] = C * inv;
    out[2][1] = (b * g - a * h) * inv;
    out[2][2] = (a * e - b * d) * inv;
    return true;
}

}  // namespace

Calibration make_calibration() {
    // 来自 captures_axis/axis_calibration.json（calibrate_axis.py 生成）。
    // 重新标定后，把新 JSON 里对应字段替换到这里即可。
    Calibration c{};
    c.yaw_axis[0] = -0.48469140759746954;
    c.yaw_axis[1] = -0.008423262987192303;
    c.yaw_axis[2] = -0.8746446638731825;
    c.yaw_rad_per_step = 3.408034961716422e-05;

    c.pitch_axis[0] = -0.8218291155057184;
    c.pitch_axis[1] = -0.1016001726404384;
    c.pitch_axis[2] = 0.5606017390505686;
    c.pitch_rad_per_step = 8.359178086997734e-06;

    c.rod_vector[0] = 17.822133846210942;
    c.rod_vector[1] = -125.22688030549155;
    c.rod_vector[2] = 44.81852411085331;

    // 第 k 行 = 第 k 轴（X/Y/Z）每步在相机系中的位移，mm/步
    const double T[3][3] = {
        {4.466835130425497e-06, -1.9622456606887404e-04,
         -3.7355816213171304e-06},
        {-1.7412279366744757e-04, -6.740976874640438e-06,
         9.609453488647366e-05},
        {-3.3014848210737385e-05, 1.938094093213426e-05,
         -7.874809873942401e-05},
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) c.translation[i][j] = T[i][j];
    }
    return c;
}

Feedforward::Feedforward(const Calibration& calibration)
    : calib_(calibration) {
    if (!invert3(calib_.translation, translation_inv_)) {
        throw std::runtime_error("枢轴前馈：步数->mm 矩阵不可逆");
    }
}

void Feedforward::rotation(double yaw, double pitch, double R[9]) const {
    const double wy[3] = {calib_.yaw_rad_per_step * yaw * calib_.yaw_axis[0],
                          calib_.yaw_rad_per_step * yaw * calib_.yaw_axis[1],
                          calib_.yaw_rad_per_step * yaw * calib_.yaw_axis[2]};
    const double wp[3] = {
        calib_.pitch_rad_per_step * pitch * calib_.pitch_axis[0],
        calib_.pitch_rad_per_step * pitch * calib_.pitch_axis[1],
        calib_.pitch_rad_per_step * pitch * calib_.pitch_axis[2]};
    double Ry[9], Rp[9];
    rodrigues(wy, Ry);
    rodrigues(wp, Rp);
    mat_mul(Ry, Rp, R);
}

void Feedforward::initialize(double x, double y, double z,
                             double yaw, double pitch) {
    const double steps[3] = {x, y, z};
    double t[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j) {
            t[j] += steps[k] * calib_.translation[k][j];
        }
    }

    double R[9], rv[3];
    rotation(yaw, pitch, R);
    mat_vec(R, calib_.rod_vector, rv);
    for (int j = 0; j < 3; ++j) pivot_[j] = t[j] + rv[j];
    initialized_ = true;
}

Xyz Feedforward::position(double yaw, double pitch) const {
    if (!initialized_) {
        throw std::runtime_error(
            "枢轴前馈尚未 initialize()，请先输入当前 x/y/z 与 yaw/pitch");
    }

    double R[9], rv[3], t[3];
    rotation(yaw, pitch, R);
    mat_vec(R, calib_.rod_vector, rv);
    for (int j = 0; j < 3; ++j) t[j] = pivot_[j] - rv[j];

    // steps = t · T⁻¹
    Xyz out;
    out.x = t[0] * translation_inv_[0][0] + t[1] * translation_inv_[1][0] +
            t[2] * translation_inv_[2][0];
    out.y = t[0] * translation_inv_[0][1] + t[1] * translation_inv_[1][1] +
            t[2] * translation_inv_[2][1];
    out.z = t[0] * translation_inv_[0][2] + t[1] * translation_inv_[1][2] +
            t[2] * translation_inv_[2][2];
    return out;
}

Steps Feedforward::rounded(double yaw, double pitch) const {
    const Xyz p = position(yaw, pitch);
    Steps s;
    s.x = static_cast<int>(std::nearbyint(p.x));
    s.y = static_cast<int>(std::nearbyint(p.y));
    s.z = static_cast<int>(std::nearbyint(p.z));
    return s;
}

void Feedforward::pivot_camera2(double out[3]) const {
    if (!initialized_) {
        throw std::runtime_error("枢轴前馈尚未 initialize()");
    }
    for (int i = 0; i < 3; ++i) out[i] = pivot_[i];
}

double Feedforward::rod_length() const {
    const double* v = calib_.rod_vector;
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

}  // namespace pivot
