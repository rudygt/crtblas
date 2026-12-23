#!/usr/bin/env python3
"""Test live drop-in BLAS interception (LD_PRELOAD=build/libcrtblas_shim.so) with NumPy."""

import time
import numpy as np


def main() -> None:
    rng = np.random.default_rng(99)

    # 1. Small matrix -> should stay on CPU BLAS (below CRTBLAS_MIN_OPS)
    a_sm = rng.standard_normal((64, 64))
    b_sm = rng.standard_normal((64, 64))
    c_sm = a_sm @ b_sm
    assert c_sm.shape == (64, 64)

    # 2. Large dense matrix -> should offload to Vulkan Ozaki-II!
    N = 1024
    A = rng.standard_normal((N, N))
    B = rng.standard_normal((N, N))
    t0 = time.perf_counter()
    C = A @ B
    t1 = time.perf_counter()
    # Check against transposed path and a sampled exact dot product
    sample_err = max(abs(C[i, j] - float(np.dot(A[i], B[:, j]))) for i in range(0, N, 64) for j in range(0, N, 64))
    print(f"NumPy {N}x{N} matmul: {(t1-t0)*1e3:.2f} ms, sample max diff vs np.dot = {sample_err:.3e}")
    assert sample_err < 1e-11, f"Unexpected error: {sample_err}"

    # 3. Transposed inputs (A.T @ B)
    C_t = A.T @ B
    sample_err_t = max(abs(C_t[i, j] - float(np.dot(A[:, i], B[:, j]))) for i in range(0, N, 64) for j in range(0, N, 64))
    print(f"NumPy {N}x{N} A.T @ B: sample max diff vs np.dot = {sample_err_t:.3e}")
    assert sample_err_t < 1e-11

    # 4. Extreme dynamic range row -> safety guard should transparently fall back to CPU BLAS!
    A_bad = A.copy()
    A_bad[0, 0] = 1e22
    A_bad[0, 1] = 1.0
    C_bad = A_bad @ B
    expected_00 = float(np.dot(A_bad[0], B[:, 0]))
    err_bad = abs(C_bad[0, 0] - expected_00) / max(1.0, abs(expected_00))
    print(f"Extreme spread row fallback check: rel_err = {err_bad:.3e}")
    assert err_bad < 1e-12

    print("NUMPY SHIM TEST PASS!")


if __name__ == "__main__":
    main()
