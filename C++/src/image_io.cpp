// -*- coding: utf-8 -*-
/*
 * 图像解码：WIC（Windows Imaging Component）。
 *
 * 不依赖 OpenCV。JPEG/PNG/BMP/TIFF 都能读，路径用 UTF-8，中文目录没问题。
 * 解码成 24bpp BGR，再按 OpenCV BGR2GRAY 的定点系数转灰度，
 * 保证与 Python 版的输入一致。
 */

#include "image_io.hpp"

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace telecentric {
namespace {

// 0 = 未初始化，1 = 正在初始化，2 = 完成
volatile LONG g_wic_state = 0;
HRESULT g_wic_hr = E_FAIL;
IWICImagingFactory* g_factory = nullptr;

void init_wic() {
    g_wic_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(g_wic_hr) && g_wic_hr != RPC_E_CHANGED_MODE) return;
    g_wic_hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr,
                                CLSCTX_INPROC_SERVER, IID_IWICImagingFactory,
                                reinterpret_cast<void**>(&g_factory));
}

void ensure_factory() {
    if (InterlockedCompareExchange(&g_wic_state, 1, 0) == 0) {
        init_wic();
        InterlockedExchange(&g_wic_state, 2);
    } else {
        while (InterlockedCompareExchange(&g_wic_state, 2, 2) != 2) {
            Sleep(0);
        }
    }
    if (FAILED(g_wic_hr) || g_factory == nullptr) {
        throw std::runtime_error("WIC 初始化失败");
    }
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                      static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("UTF-8 路径转换失败");
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                        &w[0], n);
    return w;
}

std::string hr_to_string(HRESULT hr) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%08lX",
                  static_cast<unsigned long>(hr));
    return buf;
}

struct ComPtr {
    template <typename T>
    static void release(T*& p) {
        if (p) {
            p->Release();
            p = nullptr;
        }
    }
};

}  // namespace

Image load_image_utf8(const std::string& path) {
    ensure_factory();

    const std::wstring wpath = utf8_to_wide(path);

    IWICBitmapDecoder* decoder = nullptr;
    HRESULT hr = g_factory->CreateDecoderFromFilename(
        wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad,
        &decoder);
    if (FAILED(hr)) {
        throw std::runtime_error("无法打开图片: " + path + " (hr=" +
                                 hr_to_string(hr) + ")");
    }

    IWICBitmapFrameDecode* frame = nullptr;
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr)) {
        ComPtr::release(decoder);
        throw std::runtime_error("无法读取图片帧: " + path);
    }

    IWICFormatConverter* conv = nullptr;
    hr = g_factory->CreateFormatConverter(&conv);
    if (FAILED(hr)) {
        ComPtr::release(frame);
        ComPtr::release(decoder);
        throw std::runtime_error("创建 WIC 格式转换器失败");
    }

    hr = conv->Initialize(frame, GUID_WICPixelFormat24bppBGR,
                          WICBitmapDitherTypeNone, nullptr, 0.0,
                          WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        ComPtr::release(conv);
        ComPtr::release(frame);
        ComPtr::release(decoder);
        throw std::runtime_error("图片格式不受支持: " + path);
    }

    UINT w = 0, h = 0;
    conv->GetSize(&w, &h);
    if (w == 0 || h == 0) {
        ComPtr::release(conv);
        ComPtr::release(frame);
        ComPtr::release(decoder);
        throw std::runtime_error("图片尺寸为 0: " + path);
    }

    const UINT stride = w * 3;
    std::vector<uint8_t> bgr(static_cast<size_t>(stride) * h);
    hr = conv->CopyPixels(nullptr, stride,
                          static_cast<UINT>(bgr.size()), bgr.data());
    ComPtr::release(conv);
    ComPtr::release(frame);
    ComPtr::release(decoder);
    if (FAILED(hr)) {
        throw std::runtime_error("图片像素读取失败: " + path);
    }

    Image out;
    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.gray.resize(static_cast<size_t>(w) * h);

    // OpenCV BGR2GRAY 的 14 位定点系数
    constexpr int R2Y = 4899;
    constexpr int G2Y = 9617;
    constexpr int B2Y = 1868;
    for (UINT y = 0; y < h; ++y) {
        const uint8_t* s = bgr.data() + static_cast<size_t>(y) * stride;
        uint8_t* d = out.gray.data() + static_cast<size_t>(y) * w;
        for (UINT x = 0; x < w; ++x) {
            const int b = s[3 * x + 0];
            const int g = s[3 * x + 1];
            const int r = s[3 * x + 2];
            d[x] = static_cast<uint8_t>(
                (r * R2Y + g * G2Y + b * B2Y + (1 << 13)) >> 14);
        }
    }
    return out;
}

}  // namespace telecentric
