#!/usr/bin/env bash
# 编译 C++ 版 solve_steps 测试程序与 Python 可调用的 DLL
set -e
cd "$(dirname "$0")"

GXX="${GXX:-/c/x86_64-8.1.0-release-win32-seh-rt_v6-rev0/mingw64/bin/g++}"
command -v "$GXX" >/dev/null 2>&1 || GXX=g++

mkdir -p bin

"$GXX" -O3 -march=native -std=c++17 -fopenmp -static -Iinclude \
  src/solve_steps.cpp src/image_io.cpp src/test_captures.cpp \
  -o bin/test_captures.exe \
  -lwindowscodecs -lole32 -luuid -lshell32

# DLL 要发给别人的机器：用 x86-64 基线（仅 SSE2，不含 AVX），
# 否则不支持 AVX2 的 CPU 会因非法指令崩溃。
"$GXX" -O3 -march=x86-64 -std=c++17 -fopenmp -static -shared -Iinclude \
  src/solve_steps.cpp src/c_api.cpp \
  -o bin/telecentric.dll

echo "编译成功: bin/test_captures.exe bin/telecentric.dll"
