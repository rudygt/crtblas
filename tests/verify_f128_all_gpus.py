#!/usr/bin/env python3
"""Verify bit-exactness of Vulkan crtblas FP128 (QGEMM) against CPU 34-channel CRT + exact rational oracle."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import oracle_f128 as of128  # noqa: E402


def make_f128_matrices(M: int, N: int, K: int, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Generate genuine 113-bit FP128 matrices with varied row/col scales + exact cancellation + zero row."""
    rng = np.random.default_rng(seed)
    A = np.zeros((M, K, 2), dtype=np.uint64)
    B = np.zeros((K, N, 2), dtype=np.uint64)

    # Create full 113-bit values: hi double + lo double * 2^-55, scaled across wide exponent range
    a_hi = rng.standard_normal((M, K))
    a_lo = rng.standard_normal((M, K))
    b_hi = rng.standard_normal((K, N))
    b_lo = rng.standard_normal((K, N))
    row_exp = rng.integers(-200, 201, size=M)
    col_exp = rng.integers(-200, 201, size=N)

    for i in range(M):
        s = Fraction(2) ** int(row_exp[i])
        for k in range(K):
            val = (Fraction(float(a_hi[i, k])) + Fraction(float(a_lo[i, k])) * (Fraction(2) ** -55)) * s
            A[i, k, 0], A[i, k, 1] = of128.fraction_to_f128(val)
    for k in range(K):
        for j in range(N):
            s = Fraction(2) ** int(col_exp[j])
            val = (Fraction(float(b_hi[k, j])) + Fraction(float(b_lo[k, j])) * (Fraction(2) ** -55)) * s
            B[k, j, 0], B[k, j, 1] = of128.fraction_to_f128(val)

    # Inject exact cancellation at (0, 0) and exact zero row at row 1
    if M >= 2 and N >= 2 and K >= 4 and K % 2 == 0:
        half = K // 2
        for k in range(half):
            A[0, half + k, 0] = A[0, k, 0]
            A[0, half + k, 1] = A[0, k, 1] ^ np.uint64(1 << 63)
            B[half + k, 0, 0] = B[k, 0, 0]
            B[half + k, 0, 1] = B[k, 0, 1]
        A[1, :, :] = 0
    return A, B


def verify_device(dev_spec: str, M: int, N: int, K: int) -> None:
    A, B = make_f128_matrices(M, N, K, seed=4096)
    cpu_sums, cpu_C = of128.cpu_ozaki_qgemm(A, B)

    with tempfile.TemporaryDirectory(prefix="crtblas_q_") as tmp:
        d = pathlib.Path(tmp)
        A.tofile(d / "A.f128")
        B.tofile(d / "B.f128")
        cmd = [str(ROOT / "build" / "test_qgemm"), "--verify-file", dev_spec, str(d), str(M), str(N), str(K)]
        res = subprocess.run(cmd, text=True, capture_output=True)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        res.check_returncode()

        gpu_sums = np.fromfile(d / "sums_gpu.i32", dtype=np.int32).reshape(34, M, N)
        gpu_C = np.fromfile(d / "C_gpu.f128", dtype=np.uint64).reshape(M, N, 2)

    sum_mismatches = int(np.count_nonzero(gpu_sums != cpu_sums))
    bit_mismatches = int(np.count_nonzero(gpu_C != cpu_C))

    # Exact rational error in units of 2^-113 (binary128 ULP!)
    max_norm = 0.0
    samples = [(0, 0), (1, 0), (0, 1)] + [(i, j) for i in range(2, min(M, 10)) for j in range(2, min(N, 10))]
    for i, j in samples:
        exact = sum(
            of128.f128_to_fraction(int(A[i, k, 0]), int(A[i, k, 1]))
            * of128.f128_to_fraction(int(B[k, j, 0]), int(B[k, j, 1]))
            for k in range(K)
        )
        abs_sum = sum(
            abs(
                of128.f128_to_fraction(int(A[i, k, 0]), int(A[i, k, 1]))
                * of128.f128_to_fraction(int(B[k, j, 0]), int(B[k, j, 1]))
            )
            for k in range(K)
        )
        got = of128.f128_to_fraction(int(gpu_C[i, j, 0]), int(gpu_C[i, j, 1]))
        err = abs(got - exact)
        norm = 0.0 if (abs_sum == 0 and err == 0) else (float("inf") if abs_sum == 0 else float(err / abs_sum) * (2.0 ** 113))
        if norm > max_norm:
            max_norm = norm

    print(
        f"  FP128 Oracle ({M}x{N}x{K}): "
        f"raw_i32_mismatches={sum_mismatches}/{gpu_sums.size}, "
        f"f128_raw_128bit_mismatches={bit_mismatches}/{M*N}, "
        f"cancel=({int(gpu_C[0,0,0])},{int(gpu_C[0,0,1])}), "
        f"rational_err(2^-113)={max_norm:.4f}"
    )
    assert sum_mismatches == 0, f"Raw INT32 sum mismatch on {dev_spec}!"
    assert bit_mismatches == 0, f"FP128 128-bit mismatch on {dev_spec}!"


def main() -> None:
    devices = sys.argv[1:] if len(sys.argv) > 1 else ["4070", "1080", "radv"]
    for dev in devices:
        print(f"\n--- Verifying FP128 on device: {dev} ---")
        subprocess.run([str(ROOT / "build" / "test_qgemm"), "--verify-edge", dev], check=True)
        verify_device(dev, 48, 40, 96)
        # N % 4 = 1, 2, 3: raw sums are stored with a padded row stride
        for N in (37, 38, 39):
            verify_device(dev, 20, N, 40)
    print("\nALL DEVICES FP128 128-BIT BIT-EXACT PASS!")


if __name__ == "__main__":
    main()
