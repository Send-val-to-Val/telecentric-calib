#!/usr/bin/env bash
# 编译 C++ DLL 并打包成 dist/ 下的 wheel
set -e
cd "$(dirname "$0")"

bash C++/build.sh

cp -f C++/bin/telecentric.dll solve_steps_cpp/telecentric.dll

rm -rf dist
python -m pip wheel . --no-deps --no-build-isolation -w dist

echo
echo "Wheel OK:"
ls -1 dist/*.whl
