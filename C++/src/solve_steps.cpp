// -*- coding: utf-8 -*-
/*
 * solve_steps 的 C++ 实现。
 *
 * 与 solve_steps.py 输出一致（逐张照片比对，见 test_captures.cpp）。
 * 图像处理不依赖 OpenCV，全部手写：
 *   - 5x5 高斯模糊（sigma = 1.1，REFLECT_101 边界）
 *   - Otsu 阈值
 *   - 3x3 闭运算
 *   - 行程编码 + 并查集的连通域统计（面积 / 质心 / 二阶矩）
 *   - 规则 7x7 网格打分（凸包 + 最大面积四边形 + 四角单应）
 *   - 灰度质心亚像素修正
 *
 * 并行：OpenMP，两台相机 x 两种极性 = 4 个任务同时跑。
 */

#include "solve_steps.hpp"

#include <emmintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace telecentric {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// 每线程复用缓冲区
//
// 不要直接声明带析构函数的 thread_local 对象：MinGW 生成的 DLL 会为它注册
// emutls 析构，进程正常退出时与 Python 解释器的关闭顺序冲突，导致退出阶段
// SIGSEGV（16x16 的 thread_local std::vector 即可复现）。
// 这里改为“线程首次使用时 new”，指针是 trivial 类型、不注册析构，
// 内存只在进程结束时由系统回收。
// ---------------------------------------------------------------------------
template <typename T>
T& tls_scratch() {
    static thread_local T* p = new T();
    return *p;
}

struct Point {
    double x = 0.0;
    double y = 0.0;
};

struct RoiRect {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // x1 / y1 不含
    int width() const { return x1 - x0; }
    int height() const { return y1 - y0; }
};

struct Dot {
    double area = 0.0;
    double cx = 0.0, cy = 0.0;
    double ratio = 0.0;   // 椭圆短轴 / 长轴
    double fill = 0.0;    // 面积 / 等价椭圆面积
    double circ = 0.0;    // Crofton 圆度 4*pi*A/P^2
};

struct PolarityResult {
    bool ok = false;
    std::vector<Point> pts;              // 相对 ROI 的像素坐标
    double score = kInf;
};

// ---------------------------------------------------------------------------
// ROI 状态
// ---------------------------------------------------------------------------

struct RoiState {
    bool valid = false;
    double cx = 0.0;
    double cy = 0.0;
};

// MinGW 的 win32 线程模型没有 std::mutex，这里用自旋锁（临界区只有几行）
class SpinLock {
  public:
    void lock() {
        while (g_flag.test_and_set(std::memory_order_acquire)) {
        }
    }
    void unlock() { g_flag.clear(std::memory_order_release); }

  private:
    std::atomic_flag g_flag = ATOMIC_FLAG_INIT;
};

class LockGuard {
  public:
    explicit LockGuard(SpinLock& lock) : lock_(lock) { lock_.lock(); }
    ~LockGuard() { lock_.unlock(); }
    LockGuard(const LockGuard&) = delete;
    LockGuard& operator=(const LockGuard&) = delete;

  private:
    SpinLock& lock_;
};

SpinLock g_roi_mutex;
RoiState g_roi[2];                       // [0] = LL, [1] = LR
int g_roi_width = 800;
int g_roi_height = 600;

// ---------------------------------------------------------------------------
// 时序卡尔曼滤波状态（x / y / z 各一份）
// ---------------------------------------------------------------------------

struct KalmanParams {
    bool enabled = true;
    double r2 = 4.0;     // 测量噪声方差（步^2）
    double qa2 = 0.25;   // 加速度噪声方差（步^2/帧^4）
    double gate = 8.0;   // 机动检测门限（步）
};

// 匀速模型：状态 [p, v]，F = [[1,1],[0,1]]，H = [1,0]，dt = 1 帧。
struct KalmanAxis {
    bool init = false;
    double p = 0.0;      // 位置，步
    double v = 0.0;      // 速度，步/帧
    double P00 = 0.0, P01 = 0.0, P11 = 0.0;

    void reset() { init = false; }

    double update(double z, const KalmanParams& kp) {
        if (!init) {
            init = true;
            p = z;
            v = 0.0;
            P00 = kp.r2;
            P01 = 0.0;
            P11 = kp.qa2;
            return p;
        }

        // --- 预测 ---
        const double p_pred = p + v;
        const double P00p = P00 + 2.0 * P01 + P11 + 0.25 * kp.qa2;
        const double P01p = P01 + P11 + 0.5 * kp.qa2;
        const double P11p = P11 + kp.qa2;

        const double y = z - p_pred;
        const double S = P00p + kp.r2;

        // --- 机动检测：残差远超当前不确定度，说明目标真动了，直接重启 ---
        const double gate = std::max(kp.gate, 4.0 * std::sqrt(S));
        if (std::fabs(y) > gate) {
            p = z;
            v = 0.0;
            P00 = kp.r2;
            P01 = 0.0;
            P11 = kp.qa2;
            return p;
        }

        // --- 更新 ---
        const double K0 = P00p / S;
        const double K1 = P01p / S;
        p = p_pred + K0 * y;
        v += K1 * y;
        P00 = (1.0 - K0) * P00p;
        P01 = (1.0 - K0) * P01p;
        P11 = P11p - K1 * P01p;
        return p;
    }
};

SpinLock g_kal_mutex;
KalmanParams g_kal_params;
KalmanAxis g_kal[3];   // x / y / z
double g_target_world_mm[3] = {};  // 和滤波状态共用 g_kal_mutex

// ---------------------------------------------------------------------------
// 标定参数（与 solve_steps.py 中的 CALIBRATION 完全一致）
// ---------------------------------------------------------------------------

Calibration make_calibration() {
    Calibration c;
    c.board_nx = 7;
    c.board_ny = 7;
    c.pitch_mm = 0.125;

    c.ll_camera = CameraParams{524.7523615372568, 527.5160696112129,
                               1.7060158993288006, 1.308663393373753e-08,
                               -3.984875791656601e-14, 512.0, 384.0};
    c.lr_camera = CameraParams{524.7585383807749, 525.3596872799121,
                               0.23570408548327873, -2.024475527900645e-09,
                               4.124993004229165e-15, 512.0, 384.0};

    const double R32[3][3] = {
        {0.09926068588202798, 9.89786287612282e-05, -0.9950614586252751},
        {-0.018509495130952455, 0.9998271584740271, -0.0017469309516682046},
        {0.9948892977754994, 0.018591486787873864, 0.09924536155805838},
    };
    const double t32[3] = {0.5987323024668647, -0.1265398453474271,
                           0.41369061554708275};
    const double origin[3] = {-0.41879126297159863, 0.1592304057777856, 0.0};
    // 2026-11-25：new/ 双向全行程数据重新标定
    const double world[3][3] = {
        {-0.0637528656253223, -0.9997147208272674, -0.18142251372313842},
        {-0.9226632206867624, -0.02763925163345007, 0.3983872069423391},
        {-0.5004269327091269, -0.0013301138825312993, -0.8927047014123938},
    };
    const double step[3] = {0.00019761997971102472, 0.0001949875239246268,
                            6.869026168977367e-05};

    std::memcpy(c.R32, R32, sizeof(R32));
    std::memcpy(c.t32_mm, t32, sizeof(t32));
    std::memcpy(c.origin_camera_mm, origin, sizeof(origin));
    std::memcpy(c.world_from_camera, world, sizeof(world));
    std::memcpy(c.step_mm_per_step, step, sizeof(step));
    return c;
}

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------

inline int reflect101(int i, int n) {
    // BORDER_REFLECT_101：... 3 2 | 1 2 3 | 2 1 ...
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return i;
}

inline double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    double hi = values[mid];
    if (values.size() & 1) return hi;
    double lo = *std::max_element(values.begin(), values.begin() + mid);
    return 0.5 * (lo + hi);
}

inline int py_round(double x) {
    // Python round()：四舍六入、.5 取偶
    return static_cast<int>(std::nearbyint(x));
}

// ---------------------------------------------------------------------------
// 高斯模糊 5x5（sigma = 0.3*((5-1)*0.5-1)+0.8 = 1.1），可分离实现
// ---------------------------------------------------------------------------

// 5 抽头高斯核 [9, 31, 47, 31, 9] / 127（即 sigma=1.1 核的 7 位定点近似）
// 16 位无符号整型即可容纳全部中间结果（最大 255*127 = 32385）。
inline uint8_t blur_tap(int a, int b, int c, int d, int e) {
    return static_cast<uint8_t>((9 * (a + e) + 31 * (b + d) + 47 * c + 63) /
                                127);
}

void blur5(const uint8_t* src, int w, int h, std::vector<uint8_t>& dst) {
    const size_t n = static_cast<size_t>(w) * h;
    dst.resize(n);
    struct Scratch {
        std::vector<uint8_t> tmp;
    };
    std::vector<uint8_t>& tmp = tls_scratch<Scratch>().tmp;
    tmp.resize(n);

    const __m128i z = _mm_setzero_si128();
    const __m128i k0 = _mm_set1_epi16(9);
    const __m128i k1 = _mm_set1_epi16(31);
    const __m128i k2 = _mm_set1_epi16(47);
    const __m128i rnd = _mm_set1_epi16(63);
    // x / 127 的 16 位实现：先取 (x * 516) >> 16（至多差 1），再用余数修正
    const __m128i magic = _mm_set1_epi16(516);
    const __m128i k127 = _mm_set1_epi16(127);
    const __m128i k126 = _mm_set1_epi16(126);

    // 水平方向：一行 16 像素一次
    for (int y = 0; y < h; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * w;
        uint8_t* t = tmp.data() + static_cast<size_t>(y) * w;

        int x = 0;
        for (; x < 2 && x < w; ++x) {
            t[x] = blur_tap(s[reflect101(x - 2, w)], s[reflect101(x - 1, w)],
                            s[x], s[reflect101(x + 1, w)],
                            s[reflect101(x + 2, w)]);
        }
        const int end = w - 2;   // 不足以再装一个 16 像素向量时停下
        for (; x + 16 <= end; x += 16) {
            const __m128i am2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x - 2));
            const __m128i am1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x - 1));
            const __m128i a0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
            const __m128i ap1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x + 1));
            const __m128i ap2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x + 2));

            const __m128i l0 = _mm_add_epi16(_mm_unpacklo_epi8(am2, z),
                                             _mm_unpacklo_epi8(ap2, z));
            const __m128i l1 = _mm_add_epi16(_mm_unpacklo_epi8(am1, z),
                                             _mm_unpacklo_epi8(ap1, z));
            const __m128i l2 = _mm_unpacklo_epi8(a0, z);

            const __m128i h0 = _mm_add_epi16(_mm_unpackhi_epi8(am2, z),
                                             _mm_unpackhi_epi8(ap2, z));
            const __m128i h1 = _mm_add_epi16(_mm_unpackhi_epi8(am1, z),
                                             _mm_unpackhi_epi8(ap1, z));
            const __m128i h2 = _mm_unpackhi_epi8(a0, z);

            const __m128i sl = _mm_add_epi16(
                _mm_add_epi16(_mm_mullo_epi16(l0, k0), _mm_mullo_epi16(l1, k1)),
                _mm_mullo_epi16(l2, k2));
            const __m128i sh = _mm_add_epi16(
                _mm_add_epi16(_mm_mullo_epi16(h0, k0), _mm_mullo_epi16(h1, k1)),
                _mm_mullo_epi16(h2, k2));

            const __m128i pl = _mm_add_epi16(sl, rnd);
            const __m128i ph = _mm_add_epi16(sh, rnd);
            __m128i ql = _mm_mulhi_epu16(pl, magic);
            __m128i qh = _mm_mulhi_epu16(ph, magic);
            ql = _mm_sub_epi16(
                ql, _mm_cmpgt_epi16(
                        _mm_sub_epi16(pl, _mm_mullo_epi16(ql, k127)), k126));
            qh = _mm_sub_epi16(
                qh, _mm_cmpgt_epi16(
                        _mm_sub_epi16(ph, _mm_mullo_epi16(qh, k127)), k126));

            _mm_storeu_si128(reinterpret_cast<__m128i*>(t + x),
                             _mm_packus_epi16(ql, qh));
        }
        for (; x < w; ++x) {
            t[x] = blur_tap(s[reflect101(x - 2, w)], s[reflect101(x - 1, w)],
                            s[x], s[reflect101(x + 1, w)],
                            s[reflect101(x + 2, w)]);
        }
    }

    // 垂直方向
    auto blend_row = [&](int yd, int y0, int y1, int y2, int y3, int y4) {
        const uint8_t* t0 = tmp.data() + static_cast<size_t>(y0) * w;
        const uint8_t* t1 = tmp.data() + static_cast<size_t>(y1) * w;
        const uint8_t* t2 = tmp.data() + static_cast<size_t>(y2) * w;
        const uint8_t* t3 = tmp.data() + static_cast<size_t>(y3) * w;
        const uint8_t* t4 = tmp.data() + static_cast<size_t>(y4) * w;
        uint8_t* d = dst.data() + static_cast<size_t>(yd) * w;
        int x = 0;
        for (; x + 16 <= w; x += 16) {
            const __m128i b0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t0 + x));
            const __m128i b1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1 + x));
            const __m128i b2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t2 + x));
            const __m128i b3 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t3 + x));
            const __m128i b4 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t4 + x));

            const __m128i l0 =
                _mm_add_epi16(_mm_unpacklo_epi8(b0, z), _mm_unpacklo_epi8(b4, z));
            const __m128i l1 =
                _mm_add_epi16(_mm_unpacklo_epi8(b1, z), _mm_unpacklo_epi8(b3, z));
            const __m128i l2 = _mm_unpacklo_epi8(b2, z);

            const __m128i h0 =
                _mm_add_epi16(_mm_unpackhi_epi8(b0, z), _mm_unpackhi_epi8(b4, z));
            const __m128i h1 =
                _mm_add_epi16(_mm_unpackhi_epi8(b1, z), _mm_unpackhi_epi8(b3, z));
            const __m128i h2 = _mm_unpackhi_epi8(b2, z);

            const __m128i sl = _mm_add_epi16(
                _mm_add_epi16(_mm_mullo_epi16(l0, k0), _mm_mullo_epi16(l1, k1)),
                _mm_mullo_epi16(l2, k2));
            const __m128i sh = _mm_add_epi16(
                _mm_add_epi16(_mm_mullo_epi16(h0, k0), _mm_mullo_epi16(h1, k1)),
                _mm_mullo_epi16(h2, k2));

            const __m128i pl = _mm_add_epi16(sl, rnd);
            const __m128i ph = _mm_add_epi16(sh, rnd);
            __m128i ql = _mm_mulhi_epu16(pl, magic);
            __m128i qh = _mm_mulhi_epu16(ph, magic);
            ql = _mm_sub_epi16(
                ql, _mm_cmpgt_epi16(
                        _mm_sub_epi16(pl, _mm_mullo_epi16(ql, k127)), k126));
            qh = _mm_sub_epi16(
                qh, _mm_cmpgt_epi16(
                        _mm_sub_epi16(ph, _mm_mullo_epi16(qh, k127)), k126));

            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x),
                             _mm_packus_epi16(ql, qh));
        }
        for (; x < w; ++x) {
            d[x] = blur_tap(t0[x], t1[x], t2[x], t3[x], t4[x]);
        }
    };

    for (int y = 0; y < h; ++y) {
        blend_row(y, reflect101(y - 2, h), reflect101(y - 1, h), y,
                  reflect101(y + 1, h), reflect101(y + 2, h));
    }
}

// ---------------------------------------------------------------------------
// Otsu 阈值（与 OpenCV getThreshVal_Otsu_8u 相同）
// ---------------------------------------------------------------------------

int otsu_threshold(const uint8_t* p, size_t n) {
    // 4 路直方图，打断 ++hist[p[i]] 的读写依赖链
    size_t h0[256] = {0}, h1[256] = {0}, h2[256] = {0}, h3[256] = {0};
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        ++h0[p[j]];
        ++h1[p[j + 1]];
        ++h2[p[j + 2]];
        ++h3[p[j + 3]];
    }
    size_t hist[256];
    for (int k = 0; k < 256; ++k) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];
    for (; j < n; ++j) ++hist[p[j]];

    double mu = 0.0;
    for (int i = 0; i < 256; ++i) mu += i * static_cast<double>(hist[i]);

    double q1 = 0.0, mu1 = 0.0, max_sigma = 0.0;
    int max_val = 0;
    const double total = static_cast<double>(n);
    for (int i = 0; i < 256; ++i) {
        const double p_i = static_cast<double>(hist[i]);
        if (p_i == 0.0) continue;
        q1 += p_i;
        const double q2 = total - q1;
        if (q2 <= 0.0) break;
        mu1 += i * p_i;
        const double mu2 = mu - mu1;
        const double diff = mu1 / q1 - mu2 / q2;
        const double sigma = diff * diff * q1 * q2;
        if (sigma > max_sigma) {
            max_sigma = sigma;
            max_val = i;
        }
    }
    return max_val;
}

// ---------------------------------------------------------------------------
// 3x3 闭运算（先膨胀后腐蚀，矩形结构元）
// ---------------------------------------------------------------------------

void morph3(uint8_t* m, int w, int h, bool dilate) {
    const size_t n = static_cast<size_t>(w) * h;
    struct Scratch {
        std::vector<uint8_t> tmp, out;
    };
    Scratch& s = tls_scratch<Scratch>();
    std::vector<uint8_t>& tmp = s.tmp;
    std::vector<uint8_t>& out = s.out;
    tmp.resize(n);
    out.resize(n);
    const uint8_t border = dilate ? 0 : 255;

    auto op3 = [dilate](uint8_t a, uint8_t b, uint8_t c) -> uint8_t {
        return dilate ? std::max(a, std::max(b, c))
                      : std::min(a, std::min(b, c));
    };

    const __m128i vb = _mm_set1_epi8(static_cast<char>(border));

    // 水平方向（SSE2，一次 16 像素）
    for (int y = 0; y < h; ++y) {
        const uint8_t* s = m + static_cast<size_t>(y) * w;
        uint8_t* t = tmp.data() + static_cast<size_t>(y) * w;
        t[0] = op3(border, s[0], s[1]);
        int x = 1;
        const int end = w - 1;
        if (dilate) {
            for (; x + 16 <= end; x += 16) {
                const __m128i a =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x - 1));
                const __m128i b =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
                const __m128i c =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x + 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(t + x),
                                 _mm_max_epu8(_mm_max_epu8(a, b), c));
            }
        } else {
            for (; x + 16 <= end; x += 16) {
                const __m128i a =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x - 1));
                const __m128i b =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
                const __m128i c =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x + 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(t + x),
                                 _mm_min_epu8(_mm_min_epu8(a, b), c));
            }
        }
        for (; x < end; ++x) t[x] = op3(s[x - 1], s[x], s[x + 1]);
        t[w - 1] = op3(s[w - 2], s[w - 1], border);
    }

    // 垂直方向
    for (int y = 0; y < h; ++y) {
        const uint8_t* s0 = (y > 0) ? tmp.data() + static_cast<size_t>(y - 1) * w
                                    : nullptr;
        const uint8_t* s1 = tmp.data() + static_cast<size_t>(y) * w;
        const uint8_t* s2 = (y + 1 < h)
                                ? tmp.data() + static_cast<size_t>(y + 1) * w
                                : nullptr;
        uint8_t* d = out.data() + static_cast<size_t>(y) * w;
        int x = 0;
        if (dilate) {
            for (; x + 16 <= w; x += 16) {
                const __m128i a =
                    s0 ? _mm_loadu_si128(
                             reinterpret_cast<const __m128i*>(s0 + x))
                       : vb;
                const __m128i b = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(s1 + x));
                const __m128i c =
                    s2 ? _mm_loadu_si128(
                             reinterpret_cast<const __m128i*>(s2 + x))
                       : vb;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x),
                                 _mm_max_epu8(_mm_max_epu8(a, b), c));
            }
            for (; x < w; ++x)
                d[x] = op3(s0 ? s0[x] : border, s1[x],
                           s2 ? s2[x] : border);
        } else {
            for (; x + 16 <= w; x += 16) {
                const __m128i a =
                    s0 ? _mm_loadu_si128(
                             reinterpret_cast<const __m128i*>(s0 + x))
                       : vb;
                const __m128i b = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(s1 + x));
                const __m128i c =
                    s2 ? _mm_loadu_si128(
                             reinterpret_cast<const __m128i*>(s2 + x))
                       : vb;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x),
                                 _mm_min_epu8(_mm_min_epu8(a, b), c));
            }
            for (; x < w; ++x)
                d[x] = op3(s0 ? s0[x] : border, s1[x],
                           s2 ? s2[x] : border);
        }
    }
    std::memcpy(m, out.data(), n);
}

// ---------------------------------------------------------------------------
// 连通域统计：行程编码 + 并查集
// ---------------------------------------------------------------------------

struct Run {
    int x0 = 0, x1 = 0;      // 含两端
    int y = 0;
    int parent = 0;
    double area = 0.0;
    double sx = 0.0, sy = 0.0;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
};

struct Comp {
    double area = 0.0;
    double sx = 0.0, sy = 0.0;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    double perimeter = 0.0;   // Crofton 周长估计
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // 包围盒（含两端）
};

struct CompShape {
    double cx = 0.0, cy = 0.0;
    double ratio = 0.0;   // 椭圆短轴 / 长轴
    double fill = 0.0;    // 面积 / 等价椭圆面积
    bool ok = false;
};

// 由二阶中心矩求质心、长短轴比和填充度
inline CompShape comp_shape(const Comp& c) {
    CompShape s;
    if (c.area <= 0.0) return s;
    s.cx = c.sx / c.area;
    s.cy = c.sy / c.area;
    const double mxx = c.sxx / c.area - s.cx * s.cx;
    const double myy = c.syy / c.area - s.cy * s.cy;
    const double mxy = c.sxy / c.area - s.cx * s.cy;
    const double tr = mxx + myy;
    const double det = mxx * myy - mxy * mxy;
    const double disc = std::sqrt(std::max(tr * tr / 4.0 - det, 0.0));
    const double l1 = tr / 2.0 + disc;      // 长轴方向方差
    const double l2 = tr / 2.0 - disc;      // 短轴方向方差
    if (l1 <= 1e-12) return s;
    s.ratio = std::sqrt(std::max(l2, 0.0) / l1);
    s.fill = c.area / (4.0 * kPi * std::sqrt(std::max(l1 * l2, 0.0)) +
                       1e-12);
    s.ok = true;
    return s;
}

inline int uf_find(std::vector<Run>& runs, int i) {
    int root = i;
    while (runs[root].parent != root) root = runs[root].parent;
    while (runs[i].parent != i) {
        int next = runs[i].parent;
        runs[i].parent = root;
        i = next;
    }
    return root;
}

inline void uf_unite(std::vector<Run>& runs, int a, int b) {
    int ra = uf_find(runs, a);
    int rb = uf_find(runs, b);
    if (ra != rb) runs[rb].parent = ra;
}

inline double sum_sq(int n) {   // 0^2 + ... + n^2
    if (n < 0) return 0.0;
    return static_cast<double>(n) * (n + 1) * (2.0 * n + 1) / 6.0;
}

void compute_component_perimeter(const std::vector<Run>& runs,
                                 const std::vector<int>& head,
                                 const std::vector<int>& next_run,
                                 int root, Comp& c,
                                 std::vector<uint8_t>& local);

void connected_components(const uint8_t* m, int w, int h,
                          std::vector<Comp>& comps,
                          double min_area, double max_area, double min_ratio) {
    struct Scratch {
        std::vector<Run> runs;
        std::vector<int> prev, cur;
        std::vector<int> head, next_run;   // root -> 该连通域的 run 链表
        std::vector<uint8_t> local;        // 单分量局部掩膜
    };
    Scratch& s = tls_scratch<Scratch>();
    std::vector<Run>& runs = s.runs;
    std::vector<int>& prev = s.prev;
    std::vector<int>& cur = s.cur;
    std::vector<int>& head = s.head;
    std::vector<int>& next_run = s.next_run;
    std::vector<uint8_t>& local = s.local;
    runs.clear();
    prev.clear();
    cur.clear();
    runs.reserve(static_cast<size_t>(h) * 16);

    for (int y = 0; y < h; ++y) {
        cur.clear();
        const uint8_t* row = m + static_cast<size_t>(y) * w;
        int x = 0;
        while (x < w) {
            while (x < w && row[x] == 0) ++x;
            if (x >= w) break;
            const int x0 = x;
            while (x < w && row[x] != 0) ++x;
            const int x1 = x - 1;

            Run r;
            r.x0 = x0;
            r.x1 = x1;
            r.y = y;
            r.parent = static_cast<int>(runs.size());
            r.area = static_cast<double>(x1 - x0 + 1);
            r.sx = 0.5 * (x0 + x1) * r.area;
            r.sy = static_cast<double>(y) * r.area;
            r.sxx = sum_sq(x1) - sum_sq(x0 - 1);
            r.syy = static_cast<double>(y) * y * r.area;
            r.sxy = static_cast<double>(y) * r.sx;
            const int idx = static_cast<int>(runs.size());
            runs.push_back(r);
            cur.push_back(idx);
        }

        size_t p = 0;
        for (int ci : cur) {
            const Run& cr = runs[ci];
            while (p < prev.size() && runs[prev[p]].x1 < cr.x0 - 1) ++p;
            for (size_t q = p; q < prev.size(); ++q) {
                const Run& pr = runs[prev[q]];
                if (pr.x0 > cr.x1 + 1) break;
                uf_unite(runs, ci, prev[q]);
            }
        }
        prev.swap(cur);
    }

    comps.assign(runs.size(), Comp{});
    for (size_t i = 0; i < runs.size(); ++i) {
        const int root = uf_find(runs, static_cast<int>(i));
        Comp& c = comps[root];
        if (c.area == 0.0) {
            c.x0 = runs[i].x0;
            c.x1 = runs[i].x1;
            c.y0 = runs[i].y;
            c.y1 = runs[i].y;
        } else {
            c.x0 = std::min(c.x0, runs[i].x0);
            c.x1 = std::max(c.x1, runs[i].x1);
            c.y0 = std::min(c.y0, runs[i].y);
            c.y1 = std::max(c.y1, runs[i].y);
        }
        c.area += runs[i].area;
        c.sx += runs[i].sx;
        c.sy += runs[i].sy;
        c.sxx += runs[i].sxx;
        c.syy += runs[i].syy;
        c.sxy += runs[i].sxy;
    }

    // root -> run 链表（只存下标，O(#runs) 构建）
    head.assign(comps.size(), -1);
    next_run.resize(runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        const int root = uf_find(runs, static_cast<int>(i));
        next_run[i] = head[root];
        head[root] = static_cast<int>(i);
    }

    // 只对面积/长短轴比合格的候选计算周长：在各自包围盒里建局部掩膜，
    // 不做全局标签图，避免大块背景（亮极性掩膜）的逐像素填充/清零。
    for (size_t r = 0; r < comps.size(); ++r) {
        Comp& c = comps[r];
        if (c.area < min_area || c.area > max_area) continue;
        const CompShape sh = comp_shape(c);
        if (!sh.ok || sh.ratio < min_ratio) continue;
        compute_component_perimeter(runs, head, next_run, static_cast<int>(r),
                                    c, local);
    }
}

// ---------------------------------------------------------------------------
// Crofton 周长估计：局部掩膜内扫 2x2 块。
// 对无孔实心形状，P = n2a + sqrt(2)*n3 与 OpenCV arcLength 完全一致
// （圆、方、三角、椭圆均验证过），因此圆度 4*pi*A/P^2 与 Python 版的
// cv2 圆度可比。
// ---------------------------------------------------------------------------
void compute_component_perimeter(const std::vector<Run>& runs,
                                 const std::vector<int>& head,
                                 const std::vector<int>& next_run,
                                 int root, Comp& c,
                                 std::vector<uint8_t>& local) {
    const int bw = c.x1 - c.x0 + 1;
    const int bh = c.y1 - c.y0 + 1;
    if (bw <= 0 || bh <= 0) return;
    const int stride = bw + 2;             // 左右各 1 像素 padding
    local.assign(static_cast<size_t>(stride) * (bh + 2), 0);

    for (int i = head[root]; i >= 0; i = next_run[i]) {
        const Run& run = runs[i];
        uint8_t* row = local.data() +
                       static_cast<size_t>(run.y - c.y0 + 1) * stride +
                       (run.x0 - c.x0 + 1);
        std::memset(row, 1, static_cast<size_t>(run.x1 - run.x0 + 1));
    }

    int n2a = 0, n2d = 0, n3 = 0;
    for (int y = 0; y <= bh; ++y) {
        const uint8_t* row0 = local.data() + static_cast<size_t>(y) * stride;
        const uint8_t* row1 = row0 + stride;
        for (int x = 0; x <= bw; ++x) {
            const int a = row0[x];
            const int b = row0[x + 1];
            const int cc = row1[x];
            const int dd = row1[x + 1];
            const int k = a + b + cc + dd;
            if (k == 3) {
                ++n3;
            } else if (k == 2) {
                if ((a && dd) || (b && cc)) ++n2d;
                else ++n2a;
            }
        }
    }
    c.perimeter = n2a + std::sqrt(2.0) * (n3 + n2d);
}

// ---------------------------------------------------------------------------
// 圆点候选筛选
// ---------------------------------------------------------------------------

void collect_dots(const std::vector<Comp>& comps, double min_area,
                  double max_area, double min_ratio, double min_circ,
                  std::vector<Dot>& dots) {
    dots.clear();
    for (const Comp& c : comps) {
        if (c.area < min_area || c.area > max_area) continue;
        if (c.perimeter < 1e-6) continue;
        const double circ =
            4.0 * kPi * c.area / (c.perimeter * c.perimeter);
        if (circ < min_circ) continue;
        const CompShape sh = comp_shape(c);
        if (!sh.ok || sh.ratio < min_ratio) continue;

        Dot d;
        d.area = c.area;
        d.cx = sh.cx;
        d.cy = sh.cy;
        d.ratio = sh.ratio;
        d.fill = sh.fill;
        d.circ = circ;
        dots.push_back(d);
    }
}

// 候选多于 n 时，按"形状规则 + 面积接近中位数"挑 n 个
bool choose_n_points(const std::vector<Dot>& dots, int n,
                     std::vector<Point>& out) {
    if (static_cast<int>(dots.size()) == n) {
        out.clear();
        out.reserve(n);
        for (const Dot& d : dots) out.push_back(Point{d.cx, d.cy});
        return true;
    }
    if (static_cast<int>(dots.size()) < n) return false;

    const int m = static_cast<int>(dots.size());
    std::vector<double> nn(m, kInf);
    std::vector<int> neighbor(m, 0);
    std::vector<double> d2(static_cast<size_t>(m) * m);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i == j) {
                d2[static_cast<size_t>(i) * m + j] = kInf;
                continue;
            }
            const double dx = dots[i].cx - dots[j].cx;
            const double dy = dots[i].cy - dots[j].cy;
            const double v = std::sqrt(dx * dx + dy * dy);
            d2[static_cast<size_t>(i) * m + j] = v;
            if (v < nn[i]) nn[i] = v;
        }
    }
    const double pitch = median(nn);
    if (pitch > 1e-9) {
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                const double d = d2[static_cast<size_t>(i) * m + j];
                if (d > 0.6 * pitch && d < 1.4 * pitch) ++neighbor[i];
            }
        }
    }

    std::vector<int> pool;
    for (int i = 0; i < m; ++i) {
        if (pitch <= 1e-9 || neighbor[i] >= 2) pool.push_back(i);
    }
    if (static_cast<int>(pool.size()) < n) {
        pool.resize(m);
        for (int i = 0; i < m; ++i) pool[i] = i;
    }

    std::vector<double> areas;
    areas.reserve(pool.size());
    for (int i : pool) areas.push_back(dots[i].area);
    const double med_area = std::max(median(areas), 1e-12);

    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(pool.size());
    for (int i : pool) {
        const double a = std::max(dots[i].area, 1e-12);
        // 形状规则度为主，面积偏离中位数为辅。
        // 这里沿用 fill（矩等效椭圆）而不是圆度：实测对"完美圆形杂质"更稳，
        // 圆度只用于多阈值扫描那一层。
        const double score =
            dots[i].fill - 0.15 * std::abs(std::log(a / med_area));
        ranked.emplace_back(score, i);
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const std::pair<double, int>& a,
                        const std::pair<double, int>& b) {
                         return a.first > b.first;
                     });

    out.clear();
    out.reserve(n);
    for (int k = 0; k < n; ++k) {
        const Dot& d = dots[ranked[k].second];
        out.push_back(Point{d.cx, d.cy});
    }
    return true;
}

// ---------------------------------------------------------------------------
// 规则网格打分：四角单应预测 49 点，取最近点匹配后的 RMS
// ---------------------------------------------------------------------------

double quad_area(const Point q[4]) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        const Point& a = q[i];
        const Point& b = q[(i + 1) % 4];
        s += a.x * b.y - b.x * a.y;
    }
    return 0.5 * std::abs(s);
}

double min_pair_dist(const Point q[4]) {
    double best = kInf;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const double dx = q[i].x - q[j].x;
            const double dy = q[i].y - q[j].y;
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
        }
    }
    return best;
}

bool same_quad(const Point a[4], const Point b[4], double tol = 0.5) {
    // 与顺序无关：两组四点是否一一对应且在 tol 内
    bool used[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) {
        bool found = false;
        for (int j = 0; j < 4; ++j) {
            if (used[j]) continue;
            const double dx = a[i].x - b[j].x;
            const double dy = a[i].y - b[j].y;
            if (std::sqrt(dx * dx + dy * dy) < tol) {
                used[j] = true;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

bool homography(const Point src[4], const Point dst[4], double H[9]) {
    double a[8][9] = {};
    for (int i = 0; i < 4; ++i) {
        const double x = src[i].x, y = src[i].y;
        const double X = dst[i].x, Y = dst[i].y;
        a[2 * i][0] = x;
        a[2 * i][1] = y;
        a[2 * i][2] = 1.0;
        a[2 * i][6] = -X * x;
        a[2 * i][7] = -X * y;
        a[2 * i][8] = X;
        a[2 * i + 1][3] = x;
        a[2 * i + 1][4] = y;
        a[2 * i + 1][5] = 1.0;
        a[2 * i + 1][6] = -Y * x;
        a[2 * i + 1][7] = -Y * y;
        a[2 * i + 1][8] = Y;
    }
    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 8; ++r) {
            if (std::abs(a[r][col]) > std::abs(a[pivot][col])) pivot = r;
        }
        if (std::abs(a[pivot][col]) < 1e-12) return false;
        if (pivot != col) {
            for (int k = col; k < 9; ++k) std::swap(a[col][k], a[pivot][k]);
        }
        const double inv = 1.0 / a[col][col];
        for (int k = col; k < 9; ++k) a[col][k] *= inv;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            if (f == 0.0) continue;
            for (int k = col; k < 9; ++k) a[r][k] -= f * a[col][k];
        }
    }
    for (int i = 0; i < 8; ++i) H[i] = a[i][8];
    H[8] = 1.0;
    return true;
}

void order_cw(const Point in[4], Point out[4]) {
    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < 4; ++i) {
        cx += in[i].x;
        cy += in[i].y;
    }
    cx /= 4.0;
    cy /= 4.0;
    int idx[4] = {0, 1, 2, 3};
    double ang[4];
    for (int i = 0; i < 4; ++i) {
        ang[i] = std::atan2(in[i].y - cy, in[i].x - cx);
    }
    std::sort(idx, idx + 4, [&](int a, int b) { return ang[a] < ang[b]; });
    for (int i = 0; i < 4; ++i) out[i] = in[idx[i]];
}

double corner_grid_rms(const Point corners[4], const std::vector<Point>& pts,
                       int nx, int ny, double pitch) {
    Point cw[4];
    order_cw(corners, cw);

    const double xmax = (nx - 1) * pitch;
    const double ymax = (ny - 1) * pitch;
    const Point ideal[4] = {{0.0, 0.0}, {xmax, 0.0},
                            {xmax, ymax}, {0.0, ymax}};

    const int n = nx * ny;
    const int m = static_cast<int>(pts.size());
    if (m != n) return kInf;

    std::vector<Point> pred(n);
    std::vector<char> used(m, 0);

    double best = kInf;
    for (int shift = 0; shift < 4; ++shift) {
        Point rolled[4];
        for (int i = 0; i < 4; ++i) rolled[i] = cw[(i - shift + 4) % 4];

        for (int rev = 0; rev < 2; ++rev) {
            Point dst[4];
            for (int i = 0; i < 4; ++i) dst[i] = rev ? rolled[3 - i] : rolled[i];

            double H[9];
            if (!homography(ideal, dst, H)) continue;

            for (int gy = 0; gy < ny; ++gy) {
                for (int gx = 0; gx < nx; ++gx) {
                    const double x = gx * pitch;
                    const double y = gy * pitch;
                    const double den = H[6] * x + H[7] * y + H[8];
                    Point p;
                    p.x = (H[0] * x + H[1] * y + H[2]) / den;
                    p.y = (H[3] * x + H[4] * y + H[5]) / den;
                    pred[gy * nx + gx] = p;
                }
            }

            // 贪心最近点匹配
            std::fill(used.begin(), used.end(), 0);
            double sse = 0.0;
            for (int j = 0; j < n; ++j) {
                double best_d = kInf;
                int best_k = -1;
                for (int k = 0; k < m; ++k) {
                    if (used[k]) continue;
                    const double dx = pts[k].x - pred[j].x;
                    const double dy = pts[k].y - pred[j].y;
                    const double d = dx * dx + dy * dy;
                    if (d < best_d) {
                        best_d = d;
                        best_k = k;
                    }
                }
                if (best_k < 0) break;
                used[best_k] = 1;
                sse += best_d;
            }
            const double rms = std::sqrt(sse / n);
            if (rms < best) best = rms;
        }
    }
    return best;
}

// 凸包（单调链，去除共线点）
void convex_hull(std::vector<Point> pts, std::vector<Point>& hull) {
    std::sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    int n = static_cast<int>(pts.size());
    hull.clear();
    if (n < 3) {
        hull = pts;
        return;
    }
    auto cross = [](const Point& o, const Point& a, const Point& b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    std::vector<Point> h(2 * n);
    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0.0) --k;
        h[k++] = pts[i];
    }
    for (int i = n - 2, t = k + 1; i >= 0; --i) {
        while (k >= t && cross(h[k - 2], h[k - 1], pts[i]) <= 0.0) --k;
        h[k++] = pts[i];
    }
    h.resize(k - 1);
    hull.swap(h);
}

double grid_score(const std::vector<Point>& pts, int nx, int ny,
                  double pitch) {
    if (static_cast<int>(pts.size()) != nx * ny) return kInf;

    std::vector<Point> hull;
    convex_hull(pts, hull);
    if (hull.size() < 4 || hull.size() > 24) return kInf;

    // 两遍扫描，不保存全部 C(24,4) 个四边形，避免每次解算分配几百 KB。
    const int hn = static_cast<int>(hull.size());
    double amax = 0.0;
    for (int i = 0; i < hn; ++i) {
        for (int j = i + 1; j < hn; ++j) {
            for (int k = j + 1; k < hn; ++k) {
                for (int l = k + 1; l < hn; ++l) {
                    const Point q[4] = {hull[i], hull[j], hull[k], hull[l]};
                    amax = std::max(amax, quad_area(q));
                }
            }
        }
    }
    if (amax <= 0.0) return kInf;

    Point best_max_q[4] = {};
    Point best_near_q[4] = {};
    double max_area = -1.0;
    double best_min_dist = -1.0;
    bool has_near = false;
    for (int i = 0; i < hn; ++i) {
        for (int j = i + 1; j < hn; ++j) {
            for (int k = j + 1; k < hn; ++k) {
                for (int l = k + 1; l < hn; ++l) {
                    const Point q[4] = {hull[i], hull[j], hull[k], hull[l]};
                    const double a = quad_area(q);
                    if (a > max_area) {
                        max_area = a;
                        std::copy(q, q + 4, best_max_q);
                    }
                    if (a >= amax * (1.0 - 1e-2)) {
                        const double md = min_pair_dist(q);
                        if (md > best_min_dist) {
                            best_min_dist = md;
                            std::copy(q, q + 4, best_near_q);
                            has_near = true;
                        }
                    }
                }
            }
        }
    }

    double best = kInf;
    best = std::min(best, corner_grid_rms(best_max_q, pts, nx, ny, pitch));
    if (has_near && !same_quad(best_near_q, best_max_q)) {
        best = std::min(best, corner_grid_rms(best_near_q, pts, nx, ny, pitch));
    }
    return best;
}

// ---------------------------------------------------------------------------
// 单极性检测：模糊 -> Otsu -> 闭运算 -> 连通域 -> 筛点 -> 网格打分
// ---------------------------------------------------------------------------

void run_polarity(const Image& img, const RoiRect* roi, bool dark, int nx,
                  int ny, double pitch_mm, double min_area, double max_area,
                  PolarityResult& out) {
    out.ok = false;
    out.pts.clear();
    out.score = kInf;

    int w = img.width, h = img.height, ox = 0, oy = 0;
    if (roi) {
        w = roi->width();
        h = roi->height();
        ox = roi->x0;
        oy = roi->y0;
    }
    if (w < 16 || h < 16) return;

    // 缓冲区按线程复用，避免每次都申请/缺页
    struct Scratch {
        std::vector<uint8_t> buf;
        std::vector<uint8_t> blurred;
        std::vector<uint8_t> mask;
        std::vector<Comp> comps;
        std::vector<Dot> dots;
        std::vector<Point> pts;
        std::vector<Point> last_pts;
    };
    Scratch& s = tls_scratch<Scratch>();
    std::vector<uint8_t>& buf = s.buf;
    std::vector<uint8_t>& blurred = s.blurred;
    std::vector<uint8_t>& mask = s.mask;
    std::vector<Comp>& comps = s.comps;
    std::vector<Dot>& dots = s.dots;
    std::vector<Point>& pts = s.pts;
    std::vector<Point>& last_pts = s.last_pts;

    buf.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        std::memcpy(buf.data() + static_cast<size_t>(y) * w,
                    img.gray.data() + static_cast<size_t>(y + oy) * img.width +
                        ox,
                    static_cast<size_t>(w));
    }

    blur5(buf.data(), w, h, blurred);

    const int thresh = otsu_threshold(blurred.data(), blurred.size());

    // THRESH_BINARY_INV: v > t -> 0 : 255；THRESH_BINARY: v > t -> 255 : 0
    mask.resize(blurred.size());
    {
        const size_t n = blurred.size();
        const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
        const __m128i vt = _mm_set1_epi8(static_cast<char>(thresh));
        const __m128i vtb = _mm_xor_si128(vt, bias);
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    blurred.data() + i));
            // 无符号比较 v > t（先异或 0x80 转成有符号比较）
            const __m128i gt = _mm_cmpgt_epi8(_mm_xor_si128(v, bias), vtb);
            const __m128i m =
                dark ? _mm_xor_si128(gt, _mm_set1_epi8(static_cast<char>(0xFF)))
                     : gt;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mask.data() + i), m);
        }
        for (; i < n; ++i) {
            const uint8_t v = blurred[i];
            const bool white = dark ? (v <= thresh) : (v > thresh);
            mask[i] = white ? 255 : 0;
        }
    }

    morph3(mask.data(), w, h, true);    // 膨胀
    morph3(mask.data(), w, h, false);   // 腐蚀 -> 闭运算

    // 连通域统计 + 只对面积/长短轴比合格的候选估计周长
    connected_components(mask.data(), w, h, comps, min_area, max_area, 0.35);

    // 两步检测：
    // 1) 先按最宽松条件（不滤圆度）选 49 点。网格 RMS 已经很好时直接采用，
    //    与旧版结果保持一致（那批标定照片已验证过）。
    // 2) 只有宽松结果不够好（粘连、杂点、三角标记、反光等）时，才启用
    //    圆度多阈值扫描（对应 Python detect_dots 的 cmin 循环），
    //    每档各自选 49 点并打分，取网格 RMS 最小的一组。
    static const double kGoodScore = 1.5;   // px
    static const double kCmins[4] = {0.55, 0.65, 0.75, 0.85};

    bool has_last = false;
    collect_dots(comps, min_area, max_area, 0.35, 0.0, dots);
    pts.clear();
    if (choose_n_points(dots, nx * ny, pts)) {
        const double score = grid_score(pts, nx, ny, pitch_mm);
        if (score < out.score) {
            out.score = score;
            out.pts = pts;
        }
        last_pts = pts;
        has_last = true;
        if (score < kGoodScore) {
            out.ok = true;
            return;
        }
    }

    for (double cmin : kCmins) {
        collect_dots(comps, min_area, max_area, 0.35, cmin, dots);
        pts.clear();
        if (!choose_n_points(dots, nx * ny, pts)) continue;

        bool same_as_last = has_last && pts.size() == last_pts.size();
        if (same_as_last) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (pts[i].x != last_pts[i].x || pts[i].y != last_pts[i].y) {
                    same_as_last = false;
                    break;
                }
            }
        }
        if (same_as_last) {
            if (out.score < 0.5) break;
            continue;
        }

        const double score = grid_score(pts, nx, ny, pitch_mm);
        if (score < out.score) {
            out.score = score;
            out.pts = pts;
        }
        last_pts = pts;
        has_last = true;
        if (score < 0.5) break;   // 已非常接近标准网格，提前结束
    }
    out.ok = !out.pts.empty();
}

// ---------------------------------------------------------------------------
// 亚像素修正
// ---------------------------------------------------------------------------

double estimate_pitch_px(const std::vector<Point>& pts) {
    const int n = static_cast<int>(pts.size());
    if (n < 2) return 1.0;
    std::vector<double> nn(n, kInf);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = pts[i].x - pts[j].x;
            const double dy = pts[i].y - pts[j].y;
            nn[i] = std::min(nn[i], std::sqrt(dx * dx + dy * dy));
        }
    }
    return median(nn);
}

bool dots_are_dark(const Image& img, const std::vector<Point>& pts,
                   double pitch_px) {
    const int w = img.width, h = img.height;
    double inner_sum = 0.0, outer_sum = 0.0;
    int inner_n = 0, outer_n = 0;

    const int kSample = std::min(12, static_cast<int>(pts.size()));
    const double r_ring = 0.60 * pitch_px;
    for (int i = 0; i < kSample; ++i) {
        const double u = pts[i].x, v = pts[i].y;
        const int xi = py_round(u), yi = py_round(v);
        if (xi >= 2 && xi < w - 2 && yi >= 2 && yi < h - 2) {
            double s = 0.0;
            for (int dy = -2; dy <= 2; ++dy) {
                const uint8_t* row = img.row(yi + dy);
                for (int dx = -2; dx <= 2; ++dx) s += row[xi + dx];
            }
            inner_sum += s / 25.0;
            ++inner_n;
        }
        for (int k = 0; k < 16; ++k) {
            const double a = 2.0 * kPi * k / 16.0;
            const int x = py_round(u + r_ring * std::cos(a));
            const int y = py_round(v + r_ring * std::sin(a));
            if (x >= 0 && x < w && y >= 0 && y < h) {
                outer_sum += img.row(y)[x];
                ++outer_n;
            }
        }
    }
    if (inner_n == 0 || outer_n == 0) return true;
    return (inner_sum / inner_n) < (outer_sum / outer_n);
}

std::vector<Point> refine_centers(const Image& img, const std::vector<Point>& pts,
                                  bool dark, double radius) {
    const int w = img.width, h = img.height;
    const int r = std::max(3, py_round(radius));
    std::vector<Point> out;
    out.reserve(pts.size());

    for (const Point& p : pts) {
        const int xi = py_round(p.x), yi = py_round(p.y);
        const int x0 = std::max(0, xi - r), x1 = std::min(w, xi + r + 1);
        const int y0 = std::max(0, yi - r), y1 = std::min(h, yi + r + 1);
        if (x1 - x0 < 3 || y1 - y0 < 3) {
            out.push_back(p);
            continue;
        }

        int vmin = 255, vmax = 0;
        for (int y = y0; y < y1; ++y) {
            const uint8_t* row = img.row(y);
            for (int x = x0; x < x1; ++x) {
                vmin = std::min(vmin, static_cast<int>(row[x]));
                vmax = std::max(vmax, static_cast<int>(row[x]));
            }
        }

        double sum = 0.0, sx = 0.0, sy = 0.0;
        for (int y = y0; y < y1; ++y) {
            const uint8_t* row = img.row(y);
            for (int x = x0; x < x1; ++x) {
                const int v = row[x];
                const double wgt =
                    dark ? static_cast<double>(vmax - v)
                         : static_cast<double>(v - vmin);
                if (wgt <= 0.0) continue;
                sum += wgt;
                sx += wgt * x;
                sy += wgt * y;
            }
        }
        if (sum < 1e-9) {
            out.push_back(p);
            continue;
        }
        const double nx = sx / sum;
        const double ny = sy / sum;
        const double dx = nx - p.x;
        const double dy = ny - p.y;
        if (std::sqrt(dx * dx + dy * dy) <= 2.0) {
            out.push_back(Point{nx, ny});
        } else {
            out.push_back(p);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 相机模型
// ---------------------------------------------------------------------------

struct CamXY {
    double X = 0.0;
    double Y = 0.0;
};

CamXY pixel_to_cam_xy(const CameraParams& c, double u, double v,
                      int iterations = 12) {
    const double dx = u - c.u0;
    const double dy = v - c.v0;
    double xu = dx, yu = dy;
    for (int i = 0; i < iterations; ++i) {
        const double r2 = xu * xu + yu * yu;
        double rad = 1.0 + c.k1 * r2 + c.k2 * r2 * r2;
        if (rad < 1e-9) rad = 1e-9;
        xu = dx / rad;
        yu = dy / rad;
    }
    CamXY p;
    p.X = (xu - c.gamma * yu / c.beta) / c.alpha;
    p.Y = yu / c.beta;
    return p;
}

// 3x3 线性方程组（高斯消元，部分主元）
bool solve3(double A[3][3], double b[3], double x[3]) {
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(A[r][col]) > std::abs(A[pivot][col])) pivot = r;
        }
        if (std::abs(A[pivot][col]) < 1e-12) return false;
        if (pivot != col) {
            for (int k = col; k < 3; ++k) std::swap(A[col][k], A[pivot][k]);
            std::swap(b[col], b[pivot]);
        }
        const double inv = 1.0 / A[col][col];
        for (int k = col; k < 3; ++k) A[col][k] *= inv;
        b[col] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            if (f == 0.0) continue;
            for (int k = col; k < 3; ++k) A[r][k] -= f * A[col][k];
            b[r] -= f * b[col];
        }
    }
    for (int i = 0; i < 3; ++i) x[i] = b[i];
    return true;
}

// ---------------------------------------------------------------------------
// ROI 裁剪
// ---------------------------------------------------------------------------

bool compute_roi(int w, int h, const RoiState& st, RoiRect& roi) {
    if (!st.valid) return false;
    const int rw = std::min(g_roi_width, w);
    const int rh = std::min(g_roi_height, h);
    if (rw >= w && rh >= h) return false;

    int x0 = py_round(st.cx - rw / 2.0);
    int y0 = py_round(st.cy - rh / 2.0);
    x0 = std::max(0, std::min(x0, w - rw));
    y0 = std::max(0, std::min(y0, h - rh));
    roi.x0 = x0;
    roi.y0 = y0;
    roi.x1 = x0 + rw;
    roi.y1 = y0 + rh;
    return true;
}

// ---------------------------------------------------------------------------
// 单台相机定位
// ---------------------------------------------------------------------------

struct LocateResult {
    double cam_x = 0.0;
    double cam_y = 0.0;
    double pixel_x = 0.0;
    double pixel_y = 0.0;
    bool ok = false;
};

// 从两种极性结果中选网格分数最低的
bool pick_best(const PolarityResult res[2], std::vector<Point>& pts,
               double& score) {
    int best = -1;
    for (int i = 0; i < 2; ++i) {
        if (!res[i].ok) continue;
        if (best < 0 || res[i].score < res[best].score) best = i;
    }
    if (best < 0) return false;
    pts = res[best].pts;
    score = res[best].score;
    return true;
}

void finish_locate(const Image& img, const CameraParams& cam,
                   std::vector<Point> pts, int ox, int oy,
                   LocateResult& out) {
    for (Point& p : pts) {
        p.x += ox;
        p.y += oy;
    }
    const double pitch_px = estimate_pitch_px(pts);
    const bool dark = dots_are_dark(img, pts, pitch_px);
    const std::vector<Point> refined =
        refine_centers(img, pts, dark, 0.35 * pitch_px);

    double sx = 0.0, sy = 0.0, px = 0.0, py = 0.0;
    for (const Point& p : refined) {
        const CamXY c = pixel_to_cam_xy(cam, p.x, p.y);
        sx += c.X;
        sy += c.Y;
        px += p.x;
        py += p.y;
    }
    const double n = static_cast<double>(refined.size());
    out.cam_x = sx / n;
    out.cam_y = sy / n;
    out.pixel_x = px / n;
    out.pixel_y = py / n;
    out.ok = true;
}

}  // namespace

// ===========================================================================
// 公开接口
// ===========================================================================

const Calibration& calibration() {
    static const Calibration calib = make_calibration();
    return calib;
}

void init(double x_mm, double y_mm, double z_mm) {
    if (!std::isfinite(x_mm) || !std::isfinite(y_mm) || !std::isfinite(z_mm)) {
        throw std::invalid_argument("锁定点必须是三个有限的世界坐标 (mm)");
    }
    LockGuard lock(g_kal_mutex);
    g_target_world_mm[0] = x_mm;
    g_target_world_mm[1] = y_mm;
    g_target_world_mm[2] = z_mm;
    for (KalmanAxis& axis : g_kal) axis.reset();
}

void reset_roi() {
    LockGuard lock(g_roi_mutex);
    g_roi[0] = RoiState{};
    g_roi[1] = RoiState{};
}

void set_roi_size(int width, int height) {
    g_roi_width = std::max(16, width);
    g_roi_height = std::max(16, height);
}

void set_kalman_enabled(bool enabled) {
    LockGuard lock(g_kal_mutex);
    g_kal_params.enabled = enabled;
    for (KalmanAxis& k : g_kal) k.reset();
}

bool kalman_enabled() {
    LockGuard lock(g_kal_mutex);
    return g_kal_params.enabled;
}

void reset_kalman() {
    LockGuard lock(g_kal_mutex);
    for (KalmanAxis& k : g_kal) k.reset();
}

void set_kalman_params(double meas_sigma_steps,
                       double accel_sigma_steps_per_frame2,
                       double gate_steps) {
    LockGuard lock(g_kal_mutex);
    g_kal_params.r2 = std::max(1e-9, meas_sigma_steps * meas_sigma_steps);
    g_kal_params.qa2 =
        std::max(1e-9, accel_sigma_steps_per_frame2 *
                           accel_sigma_steps_per_frame2);
    g_kal_params.gate = std::max(0.0, gate_steps);
    for (KalmanAxis& k : g_kal) k.reset();
}

Steps solve_steps(const Image& ll, const Image& lr, const Calibration& calib) {
    if (ll.empty()) throw std::runtime_error("ll_image 为空");
    if (lr.empty()) throw std::runtime_error("lr_image 为空");

    const Image* imgs[2] = {&ll, &lr};
    const CameraParams cams[2] = {calib.ll_camera, calib.lr_camera};

    // 面积门限按整幅图尺寸算（与 Python _fix_area_range 一致）
    double min_area[2], max_area[2];
    for (int c = 0; c < 2; ++c) {
        const int short_side = std::min(imgs[c]->width, imgs[c]->height);
        min_area[c] = std::max(8.0, std::pow(short_side / 80.0, 2));
        max_area[c] = std::pow(short_side / 10.0, 2);
    }

    RoiRect roi[2];
    bool has_roi[2];
    {
        LockGuard lock(g_roi_mutex);
        for (int c = 0; c < 2; ++c) {
            has_roi[c] = compute_roi(imgs[c]->width, imgs[c]->height,
                                     g_roi[c], roi[c]);
        }
    }

    const int nthreads = 4;
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    const int team = std::max(1, std::min(nthreads, max_threads));
#else
    const int team = 1;
#endif

    PolarityResult res[2][2];   // [camera][0=dark, 1=bright]
    bool need_full[2] = {false, false};
    LocateResult loc[2];

    // 所有阶段放在同一个固定大小的并行区域里。
    // libgomp 在 num_threads 变化时会重建线程团队（Windows 上约 1 ms），
    // 所以检测、重试、亚像素修正必须共用同一个团队。
#pragma omp parallel num_threads(team)
    {
        // 阶段 1：两台相机 x 两种极性，4 个检测任务
#pragma omp for schedule(static)
        for (int t = 0; t < 4; ++t) {
            const int cam = t / 2;
            const bool dark = (t % 2) == 0;
            run_polarity(*imgs[cam], has_roi[cam] ? &roi[cam] : nullptr, dark,
                         calib.board_nx, calib.board_ny, calib.pitch_mm,
                         min_area[cam], max_area[cam], res[cam][t % 2]);
        }

        // 阶段 2：判断哪台相机在 ROI 内失败、需要回退全图（只需算一次）
#pragma omp single
        {
            for (int c = 0; c < 2; ++c) {
                std::vector<Point> pts;
                double score = kInf;
                need_full[c] =
                    has_roi[c] && !pick_best(res[c], pts, score);
            }
        }

        // 阶段 3：ROI 内失败的相机回退全图重检测
#pragma omp for schedule(static)
        for (int t = 0; t < 4; ++t) {
            const int cam = t / 2;
            if (!need_full[cam]) continue;
            run_polarity(*imgs[cam], nullptr, (t % 2) == 0, calib.board_nx,
                         calib.board_ny, calib.pitch_mm, min_area[cam],
                         max_area[cam], res[cam][t % 2]);
        }

        // 阶段 4：选点 + 亚像素修正（每台相机一个任务）
#pragma omp for schedule(static)
        for (int c = 0; c < 2; ++c) {
            std::vector<Point> pts;
            double score = kInf;
            if (!pick_best(res[c], pts, score)) {
                loc[c].ok = false;
                continue;
            }
            // ROI 偏移：只有在第一次尝试用了 ROI 且没有回退全图时有效
            const bool used_roi = has_roi[c] && !need_full[c];
            const int lx = used_roi ? roi[c].x0 : 0;
            const int ly = used_roi ? roi[c].y0 : 0;
            finish_locate(*imgs[c], cams[c], std::move(pts), lx, ly, loc[c]);
        }
    }

    for (int c = 0; c < 2; ++c) {
        if (!loc[c].ok) {
            throw std::runtime_error(
                c == 0 ? "LL 图像未识别到 49 个圆点"
                       : "LR 图像未识别到 49 个圆点");
        }
    }

    {
        LockGuard lock(g_roi_mutex);
        for (int c = 0; c < 2; ++c) {
            g_roi[c].valid = true;
            g_roi[c].cx = loc[c].pixel_x;
            g_roi[c].cy = loc[c].pixel_y;
        }
    }

    // ---- 双目联立 ----
    // A = [I2; R32[:2]], b = [c2x, c2y, c3x - t0, c3y - t1]
    double A[4][3];
    A[0][0] = 1.0; A[0][1] = 0.0; A[0][2] = 0.0;
    A[1][0] = 0.0; A[1][1] = 1.0; A[1][2] = 0.0;
    for (int j = 0; j < 3; ++j) {
        A[2][j] = calib.R32[0][j];
        A[3][j] = calib.R32[1][j];
    }
    const double b[4] = {loc[0].cam_x, loc[0].cam_y,
                         loc[1].cam_x - calib.t32_mm[0],
                         loc[1].cam_y - calib.t32_mm[1]};

    double AtA[3][3] = {};
    double Atb[3] = {};
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < 3; ++i) {
            Atb[i] += A[r][i] * b[r];
            for (int j = 0; j < 3; ++j) AtA[i][j] += A[r][i] * A[r][j];
        }
    }
    double P[3];
    if (!solve3(AtA, Atb, P)) {
        throw std::runtime_error("两台相机的相对旋转退化，无法解算深度");
    }

    // 世界坐标：P_world = W * (P_cam2 - origin)
    const double d[3] = {P[0] - calib.origin_camera_mm[0],
                         P[1] - calib.origin_camera_mm[1],
                         P[2] - calib.origin_camera_mm[2]};
    double world[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) {
        world[i] = calib.world_from_camera[i][0] * d[0] +
                   calib.world_from_camera[i][1] * d[1] +
                   calib.world_from_camera[i][2] * d[2];
    }

    Steps out;
    int steps[3];
    {
        LockGuard lock(g_kal_mutex);
        double command[3];
        for (int i = 0; i < 3; ++i) {
            const double step_mm = calib.step_mm_per_step[i];
            if (step_mm <= 1e-12) {
                throw std::runtime_error("step_mm_per_step 无效");
            }
            command[i] = (g_target_world_mm[i] - world[i]) / step_mm;
            if (std::abs(command[i]) > std::numeric_limits<int>::max()) {
                throw std::overflow_error("锁定点位移超出整数步数范围");
            }
        }
        // 连续步数先过卡尔曼滤波，再取整输出
        for (int i = 0; i < 3; ++i) {
            double s = command[i];
            if (g_kal_params.enabled) s = g_kal[i].update(s, g_kal_params);
            steps[i] = py_round(s);
        }
    }
    out.x = steps[0];
    out.y = steps[1];
    out.z = steps[2];
    return out;
}

}  // namespace telecentric
