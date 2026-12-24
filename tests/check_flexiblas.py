#!/usr/bin/env python3
"""Live FlexiBLAS hook check: `make check-flexiblas FLEXIBLAS_LIBDIR=/path/to/lib`.

Runs test_flexiblas_hook.cpp against every libflexiblas(64).so found in FLEXIBLAS_LIBDIR, with
the hook enabled through environment variables and through a FlexiBLAS config file. The numerical
checks also pass on plain CPU BLAS, so each run must report the expected number of offloads.
"""

import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

# library, hook name, environment variable prefix, user config file, compile flags
VARIANTS = [
    ("flexiblas", "CRTBLAS", "FLEXIBLAS", ".flexiblasrc", []),
    ("flexiblas64", "CRTBLAS64", "FLEXIBLAS64", ".flexiblas64rc", ["-DFLEXIBLAS_INTEGER8"]),
]
OFFLOADED = ("Summary: offloaded=6 ", "cpu_small=1, fallback=1")
NOT_OFFLOADED = ("Summary: offloaded=0 ", "cpu_small=8, fallback=0")


def run(label, exe, home, env, expected):
    home.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in os.environ.items() if not k.startswith(("FLEXIBLAS", "CRTBLAS"))}
    if "CRTBLAS_ALLOW_SOFT_DP4A" in os.environ:
        base["CRTBLAS_ALLOW_SOFT_DP4A"] = os.environ["CRTBLAS_ALLOW_SOFT_DP4A"]
    res = subprocess.run([str(exe)], env={**base, "HOME": str(home), **env}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if res.returncode != 0 or not all(s in res.stdout for s in expected):
        print(res.stdout)
        sys.exit(f"FAIL {label}: exit={res.returncode}, expected {expected}")
    print(f"  PASS {label}")


def main():
    libdir, device = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
    tested = 0
    for lib, hook, prefix, rcfile, flags in VARIANTS:
        if not (libdir / f"lib{lib}.so").exists():
            continue
        tested += 1
        work = BUILD / f"check-{lib}"
        work.mkdir(parents=True, exist_ok=True)
        exe = work / "test_flexiblas_hook"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", *flags, "-o", str(exe),
                        str(ROOT / "tests" / "test_flexiblas_hook.cpp"), f"-L{libdir}", f"-l{lib}",
                        f"-Wl,-rpath,{libdir}"], check=True)
        path = {f"{prefix}_LIBRARY_PATH": str(BUILD)}

        run(f"{lib}: enabled by environment", exe, work / "home-env",
            {**path, f"{prefix}_HOOK": hook, "CRTBLAS_DEVICE": device, "CRTBLAS_VERBOSE": "1"}, OFFLOADED)

        for name, extra, expected in [("config file", "accuracy = accurate\n", OFFLOADED),
                                      ("config file, min_ops above test size", "min_ops = 300000000\n", NOT_OFFLOADED)]:
            home = work / f"home-{len(extra)}"
            home.mkdir(parents=True, exist_ok=True)
            (home / rcfile).write_text(
                f"hooks_enabled = {hook}\n\n[HOOK-{hook}]\ndevice = {device}\nverbose = 1\n{extra}")
            run(f"{lib}: {name}", exe, home, path, expected)
    if not tested:
        sys.exit(f"No libflexiblas.so or libflexiblas64.so in {libdir}")
    print("ALL FLEXIBLAS CHECKS PASS!")


if __name__ == "__main__":
    main()
