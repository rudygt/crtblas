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

    # 2. Large well-scaled dense matrix (spread <= 3) -> offloads to Vulkan even in ACCURATE and STRICT!
    N = 1024
    A = rng.uniform(0.5, 4.0, (N, N)) * rng.choice([-1.0, 1.0], (N, N))
    B = rng.uniform(0.5, 4.0, (N, N)) * rng.choice([-1.0, 1.0], (N, N))
    t0 = time.perf_counter()
    C = A @ B
    t1 = time.perf_counter()
    sample_err = max(abs(C[i, j] - float(np.dot(A[i], B[:, j]))) for i in range(0, N, 64) for j in range(0, N, 64))
    print(f"NumPy {N}x{N} matmul (well-scaled): {(t1-t0)*1e3:.2f} ms, sample max diff vs np.dot = {sample_err:.3e}")
    assert sample_err < 1e-11, f"Unexpected error: {sample_err}"

    # 3. Transposed inputs (A.T @ B)
    C_t = A.T @ B
    sample_err_t = max(abs(C_t[i, j] - float(np.dot(A[:, i], B[:, j]))) for i in range(0, N, 64) for j in range(0, N, 64))
    print(f"NumPy {N}x{N} A.T @ B: sample max diff vs np.dot = {sample_err_t:.3e}")
    assert sample_err_t < 1e-11

    # A.T @ A and A @ A.T, which NumPy computes with DSYRK, and np.cov
    x = A[:, :900]
    for name, got, want in [("A.T @ A", x.T @ x, x.T @ x.copy()), ("A @ A.T", x @ x.T, x @ x.copy().T),
                            ("np.cov", np.cov(x, rowvar=False), (x - x.mean(0)).T @ (x - x.mean(0)).copy() / (N - 1))]:
        diff = np.abs(got - want).max()
        print(f"NumPy {name}: max diff vs DGEMM = {diff:.3e}")
        assert diff < 1e-11 and np.array_equal(got, got.T)

    # 4. Reviewer adversarial spread=30 cancellation embedded in 512x512 -> default ACCURATE guard must fall back!
    A_rev = np.zeros((512, 512), dtype=np.float64)
    B_rev = np.zeros((512, 512), dtype=np.float64)
    A_rev[0, 0] = 1.0
    A_rev[0, 1] = 2.0**-30 + 2.0**-56
    B_rev[0, 0] = -(2.0**-30)
    B_rev[1, 0] = 1.0
    C_rev = A_rev @ B_rev
    assert C_rev[0, 0] == 2.0**-56, f"Reviewer spread=30 cancellation failed: got {C_rev[0, 0]!r}, expected 2^-56"
    print(f"Reviewer 512x512 spread=30 cancellation check: exact {C_rev[0, 0]:.3e} (CPU fallback)")

    # 5. Extreme dynamic range row -> safety guard should transparently fall back to CPU BLAS!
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
