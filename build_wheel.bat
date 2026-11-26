@echo off
rem Build the C++ DLL and package it into a wheel under dist\.
setlocal
cd /d "%~dp0"

call C++\build.bat
if errorlevel 1 (
  echo Build failed: C++ binaries
  exit /b 1
)

copy /y C++\bin\telecentric.dll solve_steps_cpp\telecentric.dll >nul
if errorlevel 1 (
  echo Build failed: copy DLL
  exit /b 1
)

if exist dist rmdir /s /q dist
python -m pip wheel . --no-deps --no-build-isolation -w dist
if errorlevel 1 (
  echo Build failed: wheel
  exit /b 1
)

echo.
echo Wheel OK:
dir /b dist\*.whl
