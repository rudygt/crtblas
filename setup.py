"""Builds the native libraries with make and puts them inside the crtblas Python package.

packaging/build.sh sets CRTBLAS_WHEEL_PLATFORM=win_amd64 to cross-compile the Windows package on Linux.
"""

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

PLATFORM = os.environ.get("CRTBLAS_WHEEL_PLATFORM")
LIBRARIES = ["crtblas_eigh.dll"] if PLATFORM == "win_amd64" else ["libcrtblas_eigh.so", "libcrtblas_shim.so"]


class BuildWithLibrary(build_py):
    def run(self):
        super().run()
        try:
            subprocess.run(["make", *(f"build/{library}" for library in LIBRARIES)], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(
                "Building crtblas failed. It needs Linux, make, g++, glslangValidator and the Vulkan headers "
                "(Ubuntu: sudo apt install build-essential glslang-tools libvulkan-dev)."
            ) from error
        # An editable install imports the package from the source tree.
        target = Path("python" if self.editable_mode else self.build_lib) / "crtblas"
        target.mkdir(parents=True, exist_ok=True)
        for library in LIBRARIES:
            shutil.copy2(Path("build") / library, target)


class PlatformWheel(bdist_wheel):
    """The libraries do not depend on the Python version, only on the platform."""

    def get_tag(self):
        return "py3", "none", PLATFORM or super().get_tag()[2]


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildWithLibrary, "bdist_wheel": PlatformWheel})
