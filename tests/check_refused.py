#!/usr/bin/env python3
"""Check how the shim reacts when "accurate" refuses one large product after another.

It must stop trying them all on the GPU, and say so once, unless CRTBLAS_VERBOSE=0.
"""

import os
import subprocess
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"


def run(verbose):
    env = os.environ | {"CRTBLAS_MIN_OPS": "100000", "CRTBLAS_MIN_AI": "0", "CRTBLAS_ACCURACY": "accurate"}
    env.pop("CRTBLAS_VERBOSE", None)
    if verbose is not None:
        env["CRTBLAS_VERBOSE"] = verbose
    env["LD_PRELOAD"] = str(BUILD / "libcrtblas_shim.so")
    res = subprocess.run([BUILD / "test_shim_symbols", "--refused"], env=env, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        sys.exit(f"FAIL: exit={res.returncode}\n{res.stderr}")
    return res.stderr


def check(ok, what, output):
    if not ok:
        sys.exit(f"FAIL: {what}\n{output}")


out = run("1")
# 20 calls: 4 tried, 4 skipped, 1 tried, 8 skipped, 1 tried, 2 skipped
check(out.count("Fallback to CPU BLAS") == 6, "expected 6 attempts on the GPU", out)
check("offloaded=0 " in out and "safety_fallback=20" in out, "wrong summary", out)
out = run(None)
check(out.count("CRTBLAS_ACCURACY=fast") == 1, "expected one message", out)
out = run("0")
check(out == "", "CRTBLAS_VERBOSE=0 must hide the message", out)
print("PASS refused products are skipped and reported once")
