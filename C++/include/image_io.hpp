// -*- coding: utf-8 -*-
#pragma once

#include <string>

#include "solve_steps.hpp"

namespace telecentric {

// 用 Windows Imaging Component 解码 JPG/PNG/BMP/TIFF，转成 8 位灰度图。
// path 为 UTF-8 编码，支持中文路径。失败时抛 std::runtime_error。
Image load_image_utf8(const std::string& path);

}  // namespace telecentric
