# -*- coding: utf-8 -*-
"""把 solve_steps_cpp（Python 封装 + telecentric.dll）打包成 wheel。"""

import platform
import shutil
from pathlib import Path

from setuptools import Distribution, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # 老版本 setuptools
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

HERE = Path(__file__).resolve().parent
PKG = HERE / "solve_steps_cpp"
DLL_IN_PKG = PKG / "telecentric.dll"
DLL_BUILT = HERE / "C++" / "bin" / "telecentric.dll"

# wheel 里必须带着 DLL；源码树里编译好之后自动复制一份到包目录
if not DLL_IN_PKG.is_file():
    if DLL_BUILT.is_file():
        shutil.copy2(DLL_BUILT, DLL_IN_PKG)
    else:
        raise SystemExit(
            "缺少 solve_steps_cpp/telecentric.dll，"
            "请先运行 C++/build.bat 或 C++/build.sh 编译 DLL。")


class BinaryDistribution(Distribution):
    """包里有本地 DLL，不是纯 Python 包。"""

    def has_ext_modules(self):
        return True


class PlatformWheel(_bdist_wheel):
    """DLL 与 CPython ABI 无关，打 py3-none-win_amd64 而不是 cp312-cp312-..."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        machine = platform.machine().lower()
        if machine in ("amd64", "x86_64"):
            plat = "win_amd64"
        else:
            plat = "win32"
        return "py3", "none", plat


setup(
    name="solve-steps-cpp",
    version="1.1.0",
    description="远心双目视觉三轴回原点步数解算（C++ 加速，ctypes 调用）",
    long_description=(HERE / "C++" / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=["solve_steps_cpp"],
    package_data={"solve_steps_cpp": ["telecentric.dll"]},
    include_package_data=False,
    install_requires=["numpy"],
    python_requires=">=3.8",
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": PlatformWheel},
    zip_safe=False,
)
