"""Compares the browser engine (web/crtblas-webgpu.js) with crtblas, bit by bit, and the ice
crystal demo with known results. Run with `make check-web`.

Usage: check_web.py DEVICE    Needs Node.js. NODE_PATH_WEBGPU is a folder with `npm install webgpu`.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import crtblas

here = Path(__file__).resolve().parent
rng = np.random.default_rng(3)
# M, N, K, and the range of the exponents. They cover one number, partial tiles and large K.
SIZES = [(1, 1, 1, 0), (3, 5, 7, 2), (64, 64, 32, 0), (65, 63, 33, 8), (130, 70, 100, 40), (37, 200, 513, 100),
         (128, 384, 128, 5)]


def random_matrix(m: int, n: int, spread: int, dtype: np.dtype) -> np.ndarray:
    x = rng.uniform(-1, 1, (m, n)).astype(dtype)
    if dtype != np.float64:  # fill all the digits
        x = x + (rng.uniform(-1, 1, (m, n)) * 2.0**-54).astype(dtype) + (rng.uniform(-1, 1, (m, n)) * 2.0**-100).astype(dtype)
    return x * np.exp2(rng.integers(-spread, spread + 1, (m, n)).astype(float)).astype(dtype)


with tempfile.TemporaryDirectory() as folder, crtblas.Device(sys.argv[1]) as gpu:
    cases = []
    for name, dtype in (("f64", np.dtype(np.float64)), ("f128", crtblas.quad)):
        for i, (m, n, k, spread) in enumerate(SIZES):
            a, b = random_matrix(m, k, spread, dtype), random_matrix(k, n, spread, dtype)
            if i == 4:  # rows and columns of zeros
                a[3] = a[3] * 0
                b[:, 5] = b[:, 5] * 0
            for letter, x in zip("abc", (a, b, gpu.matmul(a, b) + np.zeros(1, dtype=dtype))):  # + 0 turns -0 into 0
                Path(folder, f"{name}-{i}-{letter}").write_bytes(np.ascontiguousarray(x).tobytes())
            cases.append({"format": name, "file": f"{name}-{i}", "M": m, "N": n, "K": k})
    Path(folder, "cases.json").write_text(json.dumps(cases))
    sys.exit(subprocess.run(["node", here / "check_web.mjs", folder, os.environ["NODE_PATH_WEBGPU"]]).returncode)
