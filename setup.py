"""Builds the native library with make and puts it inside the crtblas Python package."""

import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

LIBRARY = "libcrtblas_eigh.so"


class BuildWithLibrary(build_py):
    def run(self):
        super().run()
        try:
            subprocess.run(["make", f"build/{LIBRARY}"], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(
                "Building crtblas failed. It needs make, g++, glslangValidator and the Vulkan headers "
                "(Ubuntu: sudo apt install build-essential glslang-tools libvulkan-dev)."
            ) from error
        # An editable install imports the package from the source tree.
        target = Path("python" if self.editable_mode else self.build_lib) / "crtblas" / LIBRARY
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path("build") / LIBRARY, target)


class PlatformWheel(bdist_wheel):
    """The library does not depend on the Python version, only on the platform."""

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildWithLibrary, "bdist_wheel": PlatformWheel})
