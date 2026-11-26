// -*- coding: utf-8 -*-
/*
 * C++ 版 test.py：
 *   遍历 captures/{x,y,z}/g1 下的 LL/LR 照片，调用 solve_steps，
 *   以每组第一张成功照片为参考，输出相对位移（电机步数）。
 *   最后做解算速度测试。
 *
 * 原图识别失败时自动回退到 captures_processed/ 下的同名图片，
 * 与 test.py 的 solve_pair 行为一致。
 */

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <exception>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "image_io.hpp"
#include "solve_steps.hpp"

using telecentric::Image;
using telecentric::Steps;
using std::wstring;

namespace {

const wchar_t* kExts[] = {L".bmp", L".png", L".jpg", L".jpeg", L".tif",
                          L".tiff"};

std::string wide_to_utf8(const wstring& w) {
    if (w.empty()) return std::string();
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(),
                                      static_cast<int>(w.size()), nullptr, 0,
                                      nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                        &s[0], n, nullptr, nullptr);
    return s;
}

wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                      static_cast<int>(s.size()), nullptr, 0);
    wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                        &w[0], n);
    return w;
}

std::wstring upper_to_lower(std::wstring s) {
    for (wchar_t& c : s) c = static_cast<wchar_t>(std::towlower(c));
    return s;
}

bool is_directory(const wstring& p) {
    const DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES &&
           (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool is_regular_file(const wstring& p) {
    const DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES &&
           (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

std::vector<wstring> list_dir(const wstring& dir) {
    std::vector<wstring> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        const wstring name = fd.cFileName;
        if (name == L"." || name == L"..") continue;
        out.push_back(dir + L"\\" + name);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out;
}

wstring file_name(const wstring& p) {
    const size_t pos = p.find_last_of(L"\\/");
    return pos == wstring::npos ? p : p.substr(pos + 1);
}

wstring file_stem(const wstring& p) {
    const wstring name = file_name(p);
    const size_t dot = name.find_last_of(L'.');
    return dot == wstring::npos ? name : name.substr(0, dot);
}

wstring file_ext(const wstring& p) {
    const wstring name = file_name(p);
    const size_t dot = name.find_last_of(L'.');
    return dot == wstring::npos ? wstring() : name.substr(dot);
}

bool has_image_ext(const wstring& p) {
    const wstring ext = upper_to_lower(file_ext(p));
    for (const wchar_t* e : kExts) {
        if (ext == e) return true;
    }
    return false;
}

// "LL_10" 里的第一个数字串 -> 10
bool parse_number(const wstring& p, int& value) {
    const wstring stem = file_stem(p);
    size_t i = 0;
    while (i < stem.size() && !std::iswdigit(stem[i])) ++i;
    if (i >= stem.size()) return false;
    int v = 0;
    while (i < stem.size() && std::iswdigit(stem[i])) {
        v = v * 10 + (stem[i] - L'0');
        ++i;
    }
    value = v;
    return true;
}

bool natural_less(const wstring& a, const wstring& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (std::iswdigit(a[i]) && std::iswdigit(b[j])) {
            size_t i2 = i, j2 = j;
            while (i2 < a.size() && std::iswdigit(a[i2])) ++i2;
            while (j2 < b.size() && std::iswdigit(b[j2])) ++j2;
            wstring na = a.substr(i, i2 - i);
            wstring nb = b.substr(j, j2 - j);
            const size_t za = na.find_first_not_of(L'0');
            const size_t zb = nb.find_first_not_of(L'0');
            if (za == wstring::npos) na = L"0";
            else na = na.substr(za);
            if (zb == wstring::npos) nb = L"0";
            else nb = nb.substr(zb);
            if (na.size() != nb.size()) return na.size() < nb.size();
            if (na != nb) return na < nb;
            i = i2;
            j = j2;
        } else {
            const wchar_t ca = static_cast<wchar_t>(std::towlower(a[i]));
            const wchar_t cb = static_cast<wchar_t>(std::towlower(b[j]));
            if (ca != cb) return ca < cb;
            ++i;
            ++j;
        }
    }
    return a.size() < b.size();
}

std::vector<wstring> list_images(const wstring& dir) {
    std::vector<wstring> out;
    if (!is_directory(dir)) return out;
    for (const wstring& p : list_dir(dir)) {
        if (is_regular_file(p) && has_image_ext(p)) out.push_back(p);
    }
    std::sort(out.begin(), out.end(),
              [](const wstring& a, const wstring& b) {
                  return natural_less(file_name(a), file_name(b));
              });
    return out;
}

struct Pair {
    int step = 0;
    wstring ll;
    wstring lr;
};

std::vector<Pair> group_pairs(const wstring& group) {
    std::vector<wstring> ll_imgs, lr_imgs;
    for (const wstring& p : list_images(group)) {
        const wstring stem = upper_to_lower(file_stem(p));
        if (stem.rfind(L"ll", 0) == 0)
            ll_imgs.push_back(p);
        else if (stem.rfind(L"lr", 0) == 0)
            lr_imgs.push_back(p);
    }
    if (ll_imgs.empty() || lr_imgs.empty()) return {};

    std::vector<int> ln(ll_imgs.size()), rn(lr_imgs.size());
    bool ok = true;
    for (size_t i = 0; i < ll_imgs.size(); ++i)
        ok = ok && parse_number(ll_imgs[i], ln[i]);
    for (size_t i = 0; i < lr_imgs.size(); ++i)
        ok = ok && parse_number(lr_imgs[i], rn[i]);

    std::vector<Pair> pairs;
    if (ok) {
        std::vector<int> ls = ln, rs = rn;
        std::sort(ls.begin(), ls.end());
        std::sort(rs.begin(), rs.end());
        if (ls == rs) {
            for (size_t i = 0; i < ln.size(); ++i) {
                for (size_t j = 0; j < rn.size(); ++j) {
                    if (ln[i] == rn[j]) {
                        pairs.push_back(Pair{ln[i], ll_imgs[i], lr_imgs[j]});
                        break;
                    }
                }
            }
            std::sort(pairs.begin(), pairs.end(),
                      [](const Pair& a, const Pair& b) {
                          return a.step < b.step;
                      });
            return pairs;
        }
    }
    if (ll_imgs.size() != lr_imgs.size()) return {};
    for (size_t i = 0; i < ll_imgs.size(); ++i) {
        pairs.push_back(Pair{static_cast<int>(i), ll_imgs[i], lr_imgs[i]});
    }
    return pairs;
}

std::vector<wstring> split_path(const wstring& p) {
    std::vector<wstring> parts;
    size_t start = 0;
    while (start <= p.size()) {
        size_t pos = p.find_first_of(L"\\/", start);
        if (pos == wstring::npos) {
            parts.push_back(p.substr(start));
            break;
        }
        parts.push_back(p.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

// captures/... -> captures_processed/...
bool processed_candidate(const wstring& p, wstring& out) {
    const std::vector<wstring> parts = split_path(p);
    for (size_t i = 0; i < parts.size(); ++i) {
        if (parts[i] != L"captures") continue;
        wstring cand;
        for (size_t k = 0; k < parts.size(); ++k) {
            if (k == i) {
                cand += (cand.empty() ? L"" : L"\\");
                cand += L"captures_processed";
            } else if (k + 1 == parts.size()) {
                // 文件名单独处理
            } else {
                cand += (cand.empty() ? L"" : L"\\");
                cand += parts[k];
            }
        }
        for (const wchar_t* ext : kExts) {
            const wstring f = cand + L"\\" + file_stem(p) + ext;
            if (is_regular_file(f)) {
                out = f;
                return true;
            }
        }
        return false;
    }
    return false;
}

Image load_image(const wstring& path) {
    return telecentric::load_image_utf8(wide_to_utf8(path));
}

struct Row {
    std::string group;
    int step = 0;
    bool ok = false;
    Steps move;
    Steps raw;
    bool has_raw = false;
    std::string error;
};

bool g_show_raw = false;

bool solve_pair(const wstring& ll_path, const wstring& lr_path, Steps& out,
                wstring& used_ll, wstring& used_lr, std::string& error) {
    // captures 里每张照片都是独立测量（不是伺服时序），先清空滤波器
    telecentric::reset_kalman();
    try {
        out = telecentric::solve_steps(load_image(ll_path), load_image(lr_path));
        used_ll = ll_path;
        used_lr = lr_path;
        return true;
    } catch (const std::exception& first) {
        wstring alt_ll, alt_lr;
        if (!processed_candidate(ll_path, alt_ll) ||
            !processed_candidate(lr_path, alt_lr)) {
            error = first.what();
            return false;
        }
        try {
            out = telecentric::solve_steps(load_image(alt_ll),
                                           load_image(alt_lr));
            used_ll = alt_ll;
            used_lr = alt_lr;
            return true;
        } catch (const std::exception& second) {
            error = second.what();
            return false;
        }
    }
}

void print_row(const Row& r) {
    if (!r.ok) {
        std::printf("%-6s%6d  [跳过] %s\n", r.group.c_str(), r.step,
                    r.error.c_str());
        return;
    }
    std::printf("%-6s%6d%+12d%+12d%+12d", r.group.c_str(), r.step,
                r.move.x, r.move.y, r.move.z);
    if (g_show_raw) {
        std::printf("   raw=(%d, %d, %d)", r.raw.x, r.raw.y, r.raw.z);
    }
    std::printf("\n");
}

struct BenchPair {
    Image ll;
    Image lr;
};

bool run_axis(const wstring& captures, const std::string& axis,
              std::vector<std::pair<wstring, wstring>>& used_pairs) {
    const wstring axis_dir = captures + L"\\" + utf8_to_wide(axis);
    if (!is_directory(axis_dir)) {
        std::printf("\n[%s] 文件夹不存在: %s\n", axis.c_str(),
                    wide_to_utf8(axis_dir).c_str());
        return false;
    }

    std::vector<wstring> groups;
    for (const wstring& p : list_dir(axis_dir)) {
        if (is_directory(p) && file_name(p)[0] != L'.') groups.push_back(p);
    }
    std::sort(groups.begin(), groups.end(),
              [](const wstring& a, const wstring& b) {
                  return natural_less(file_name(a), file_name(b));
              });

    std::vector<Row> rows;
    std::vector<std::string> empty_groups;
    bool has_ref = false;
    Steps ref{};
    std::string ref_group;
    int ref_step = 0;

    for (const wstring& group : groups) {
        const std::vector<Pair> pairs = group_pairs(group);
        if (pairs.empty()) {
            empty_groups.push_back(wide_to_utf8(file_name(group)));
            continue;
        }
        telecentric::reset_roi();

        for (const Pair& pr : pairs) {
            Row row;
            row.group = wide_to_utf8(file_name(group));
            row.step = pr.step;
            Steps steps;
            wstring used_ll, used_lr;
            std::string err;
            if (!solve_pair(pr.ll, pr.lr, steps, used_ll, used_lr, err)) {
                row.ok = false;
                row.error = err;
                rows.push_back(row);
                continue;
            }
            if (!has_ref) {
                has_ref = true;
                ref = steps;
                ref_group = row.group;
                ref_step = row.step;
            }
            row.ok = true;
            row.raw = steps;
            row.move.x = ref.x - steps.x;
            row.move.y = ref.y - steps.y;
            row.move.z = ref.z - steps.z;
            rows.push_back(row);

            // 记录实际使用（原图或预处理图）的路径，供性能测试
            used_pairs.emplace_back(used_ll, used_lr);
        }
    }

    std::printf("\n");
    std::printf("=================================================================="
                "======\n");
    if (!has_ref) {
        std::printf("[%s] 没有任何照片解算成功\n", axis.c_str());
        std::printf("=================================================================="
                    "======\n");
        return false;
    }

    std::printf("[%s] 参考: %s/%s step %d\n", axis.c_str(), axis.c_str(),
                ref_group.c_str(), ref_step);
    std::printf("=================================================================="
                "======\n");
    std::printf("%-6s%6s%12s%12s%12s\n", "组", "步号", "Δx(步)", "Δy(步)",
                "Δz(步)");
    std::printf("------------------------------------------------------------------"
                "------\n");
    for (const Row& r : rows) print_row(r);
    std::printf("------------------------------------------------------------------"
                "------\n");
    std::printf("Δ = 参考照片回原点步数 - 当前照片回原点步数；正值表示沿该轴电机正方向"
                "移动。\n");
    if (!empty_groups.empty()) {
        std::string joined;
        for (size_t i = 0; i < empty_groups.size(); ++i) {
            if (i) joined += ", ";
            joined += empty_groups[i];
        }
        std::printf("（以下文件夹没有照片，已跳过: %s）\n", joined.c_str());
    }
    return true;
}

// MinGW(win32 线程模型) 的 steady_clock 精度不足，计时改用 QPC
double qpc_ms() {
    static const double freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return 1000.0 * static_cast<double>(c.QuadPart) / freq;
}

// ---------------------------------------------------------------------------
// 卡尔曼滤波效果验证
// 同一姿态下让图像产生随机亚像素位移（模拟振动/抖动），比较滤波前后的
// 输出步数抖动与跳变次数。两遍使用完全相同的位移序列。
// ---------------------------------------------------------------------------

Image shift_image(const Image& src, double dx, double dy) {
    const int w = src.width, h = src.height;
    Image out;
    out.width = w;
    out.height = h;
    out.gray.resize(src.gray.size());
    for (int y = 0; y < h; ++y) {
        const double sy = y - dy;
        const int y0 = static_cast<int>(std::floor(sy));
        const double fy = sy - y0;
        const int y0c = std::max(0, std::min(h - 1, y0));
        const int y1c = std::max(0, std::min(h - 1, y0 + 1));
        const uint8_t* r0 = src.gray.data() + static_cast<size_t>(y0c) * w;
        const uint8_t* r1 = src.gray.data() + static_cast<size_t>(y1c) * w;
        uint8_t* d = out.gray.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const double sx = x - dx;
            const int x0 = static_cast<int>(std::floor(sx));
            const double fx = sx - x0;
            const int x0c = std::max(0, std::min(w - 1, x0));
            const int x1c = std::max(0, std::min(w - 1, x0 + 1));
            const double v = r0[x0c] * (1.0 - fx) * (1.0 - fy) +
                             r0[x1c] * fx * (1.0 - fy) +
                             r1[x0c] * (1.0 - fx) * fy + r1[x1c] * fx * fy;
            d[x] = static_cast<uint8_t>(v + 0.5);
        }
    }
    return out;
}

struct AxisStat {
    double mean = 0.0;
    double sd = 0.0;
    int jumps = 0;   // 相邻帧输出变化的次数
};

int axis_value(const Steps& s, int axis) {
    return axis == 0 ? s.x : (axis == 1 ? s.y : s.z);
}

AxisStat axis_stat(const std::vector<Steps>& v, int axis, int from) {
    double sum = 0.0, sum2 = 0.0;
    int n = 0, jumps = 0;
    for (int i = from; i < static_cast<int>(v.size()); ++i) {
        const int cur = axis_value(v[i], axis);
        sum += cur;
        sum2 += static_cast<double>(cur) * cur;
        ++n;
        if (i > from && cur != axis_value(v[i - 1], axis)) ++jumps;
    }
    AxisStat st;
    if (n == 0) return st;
    st.mean = sum / n;
    const double var = std::max(0.0, sum2 / n - st.mean * st.mean);
    st.sd = std::sqrt(var);
    st.jumps = jumps;
    return st;
}

void run_kalman_demo(const std::vector<std::pair<wstring, wstring>>& paths) {
    if (paths.empty()) return;

    const int frames = 100;
    const int warm = 30;
    const double range = 0.4;   // 每帧随机位移幅度，像素
    Image ll = load_image(paths[0].first);
    Image lr = load_image(paths[0].second);
    if (ll.empty() || lr.empty()) return;

    auto offsets = [&](int f, double& a, double& b, double& c, double& d) {
        unsigned s = 0x9E3779B9u ^
                     (static_cast<unsigned>(f) * 2654435761u);
        auto next = [&]() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return (static_cast<double>(s) / 4294967296.0 - 0.5) * range;
        };
        a = next();
        b = next();
        c = next();
        d = next();
    };

    std::vector<Steps> raw(frames), filt(frames);
    int raw_fail = 0, filt_fail = 0;

    // 第一遍：关闭滤波
    telecentric::set_kalman_enabled(false);
    telecentric::reset_roi();
    for (int f = 0; f < frames; ++f) {
        double ax, ay, bx, by;
        offsets(f, ax, ay, bx, by);
        try {
            raw[f] = telecentric::solve_steps(shift_image(ll, ax, ay),
                                              shift_image(lr, bx, by));
        } catch (const std::exception&) {
            ++raw_fail;
        }
    }

    // 第二遍：开启滤波，位移序列完全相同
    telecentric::set_kalman_enabled(true);
    telecentric::reset_roi();
    for (int f = 0; f < frames; ++f) {
        double ax, ay, bx, by;
        offsets(f, ax, ay, bx, by);
        try {
            filt[f] = telecentric::solve_steps(shift_image(ll, ax, ay),
                                               shift_image(lr, bx, by));
        } catch (const std::exception&) {
            ++filt_fail;
        }
    }

    std::printf("\n卡尔曼滤波效果（同一姿态，每帧随机亚像素位移 ±%.1f px，%d 帧，"
                "统计后 %d 帧）\n",
                range, frames, frames - warm);
    std::printf("------------------------------------------------------------------"
                "------\n");
    std::printf("%-6s%16s%16s%14s%14s\n", "axis", "raw sigma(step)",
                "filtered sigma", "raw jumps", "flt jumps");
    for (int a = 0; a < 3; ++a) {
        const AxisStat r = axis_stat(raw, a, warm);
        const AxisStat f = axis_stat(filt, a, warm);
        std::printf("%-6c%16.2f%16.2f%14d%14d\n", "xyz"[a], r.sd, f.sd,
                    r.jumps, f.jumps);
    }
    std::printf("sigma = 输出步数的标准差；jumps = 相邻帧输出改变的次数。\n");
    if (raw_fail || filt_fail) {
        std::printf("（识别失败帧：原始 %d，滤波 %d）\n", raw_fail, filt_fail);
    }

    telecentric::set_kalman_enabled(true);   // 恢复默认，并清空状态
    telecentric::reset_roi();
}

void run_benchmark(const std::vector<std::pair<wstring, wstring>>& paths) {
    if (paths.empty()) return;

    std::printf("\n性能测试\n");
    std::printf("------------------------------------------------------------------"
                "------\n");

    // 解码耗时
    std::vector<BenchPair> images(paths.size());
    const double t0 = qpc_ms();
    for (size_t i = 0; i < paths.size(); ++i) {
        images[i].ll = load_image(paths[i].first);
        images[i].lr = load_image(paths[i].second);
    }
    const double t1 = qpc_ms();
    const double load_ms = (t1 - t0) / static_cast<double>(paths.size());
    std::printf("图像解码（磁盘 -> 内存）: 平均 %.2f ms/对\n", load_ms);

    // 冷启动：清空 ROI，首帧走全图
    telecentric::reset_roi();
    const double c0 = qpc_ms();
    try {
        telecentric::solve_steps(images[0].ll, images[0].lr);
    } catch (const std::exception& e) {
        std::printf("冷启动解算失败: %s\n", e.what());
        return;
    }
    const double c1 = qpc_ms();
    const double cold_ms = c1 - c0;
    std::printf("冷启动（首帧，全图识别）: %.2f ms\n", cold_ms);

    // 预热
    for (int it = 0; it < 3; ++it) {
        telecentric::reset_roi();
        for (const BenchPair& bp : images) {
            telecentric::solve_steps(bp.ll, bp.lr);
        }
    }

    const int rounds = 20;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(rounds) * images.size());
    for (int it = 0; it < rounds; ++it) {
        telecentric::reset_roi();
        for (const BenchPair& bp : images) {
            telecentric::reset_kalman();   // 每对图像视为独立一帧
            const double s0 = qpc_ms();
            telecentric::solve_steps(bp.ll, bp.lr);
            const double s1 = qpc_ms();
            samples.push_back(s1 - s0);
        }
    }

    double sum = 0.0, best = 1e9, worst = 0.0;
    for (double v : samples) {
        sum += v;
        best = std::min(best, v);
        worst = std::max(worst, v);
    }
    const double avg = sum / static_cast<double>(samples.size());
    std::printf("解算（图像已预载）: 平均 %.2f ms/对   最快 %.2f   最慢 %.2f"
                "   （%d 轮 × %zu 对）\n",
                avg, best, worst, rounds, images.size());
#ifdef _OPENMP
    std::printf("OpenMP 最大线程数: %d\n", omp_get_max_threads());
#endif
}

}  // namespace

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);

    wstring root;
    for (int i = 1; i < argc; ++i) {
        if (wstring(argv[i]) == L"--raw") {
            g_show_raw = true;
        } else if (root.empty()) {
            root = argv[i];
        }
    }
    if (root.empty()) {
        wchar_t exe[MAX_PATH] = {0};
        GetModuleFileNameW(nullptr, exe, MAX_PATH);
        // exe 位于 C++/bin/ -> 上三级是项目根目录
        wstring p = exe;
        for (int i = 0; i < 3; ++i) {
            const size_t pos = p.find_last_of(L"\\/");
            p = (pos == wstring::npos) ? wstring() : p.substr(0, pos);
        }
        root = p;
    }
    LocalFree(argv);

    const wstring captures = root + L"\\captures";
    std::printf("数据目录: %s\n", wide_to_utf8(captures).c_str());

    std::vector<std::pair<wstring, wstring>> used_pairs;
    bool any_success = false;
    for (const char* axis : {"x", "y", "z"}) {
        if (run_axis(captures, axis, used_pairs)) any_success = true;
    }
    std::printf("\n");

    if (!any_success) return 1;

    try {
        run_kalman_demo(used_pairs);
    } catch (const std::exception& e) {
        std::printf("滤波验证失败: %s\n", e.what());
    }

    try {
        run_benchmark(used_pairs);
    } catch (const std::exception& e) {
        std::printf("性能测试失败: %s\n", e.what());
    }
    return 0;
}
