// -*- coding: utf-8 -*-
/*
 * solve_steps C++ 最小调用示例
 *
 * 编译（在 Solve_Core_Cpp 目录下）：
 *   g++ -O3 -std=c++17 -fopenmp -static -Iinclude ^
 *       examples\cpp_example.cpp src\solve_steps.cpp src\image_io.cpp ^
 *       -o bin\cpp_example.exe -lwindowscodecs -lole32 -luuid -lshell32
 *
 * 运行：
 *   bin\cpp_example.exe LL.png LR.png
 */

#include <cstdio>
#include <exception>

#include "image_io.hpp"
#include "solve_steps.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "用法: %s LL.png LR.png\n"
                     "输出: {\"x\": .., \"y\": .., \"z\": ..}（回到原点的步数）\n",
                     argv[0]);
        return 2;
    }

    try {
        // UTF-8 路径，JPG/PNG/BMP/TIFF 均可
        const telecentric::Image ll = telecentric::load_image_utf8(argv[1]);
        const telecentric::Image lr = telecentric::load_image_utf8(argv[2]);

        // 单次独立测量：清空时序卡尔曼状态
        telecentric::reset_kalman();
        const telecentric::Steps s = telecentric::solve_steps(ll, lr);

        std::printf("{\"x\": %d, \"y\": %d, \"z\": %d}\n", s.x, s.y, s.z);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "解算失败: %s\n", e.what());
        return 1;
    }
}
