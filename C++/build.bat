@echo off
rem Build the C++ solve_steps test program and the Python-callable DLL.
setlocal
cd /d "%~dp0"

set GXX=C:\x86_64-8.1.0-release-win32-seh-rt_v6-rev0\mingw64\bin\g++.exe
if not exist "%GXX%" set GXX=g++

if not exist bin mkdir bin

"%GXX%" -O3 -march=native -std=c++17 -fopenmp -static -Iinclude ^
  src\solve_steps.cpp src\image_io.cpp src\test_captures.cpp ^
  -o bin\test_captures.exe ^
  -lwindowscodecs -lole32 -luuid -lshell32

if errorlevel 1 (
  echo Build failed: test_captures
  exit /b 1
)

rem DLL is shipped to other machines: use x86-64 baseline (SSE2 only, no AVX),
rem otherwise CPUs without AVX2 would crash with an illegal instruction.
"%GXX%" -O3 -march=x86-64 -std=c++17 -fopenmp -static -shared -Iinclude ^
  src\solve_steps.cpp src\c_api.cpp ^
  -o bin\telecentric.dll

if errorlevel 1 (
  echo Build failed: telecentric.dll
  exit /b 1
)

echo Build OK: bin\test_captures.exe bin\telecentric.dll
