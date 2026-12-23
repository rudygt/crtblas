#!/usr/bin/env python3
"""Independent exact-rational accuracy report for crtblas (FP64 & FP128).

Separately reports:
  1. Reconstruction bit-exactness vs CPU CRT oracle (validates quantized pipeline)
  2. Max ULP error vs exact rational product of original unquantized operands
  3. Max relative error vs exact rational product
  4. Componentwise backward error |C - AB| / (|A||B|) and row-normwise error |C - AB| / (||A_i||_inf ||B_j||_inf)
  5. Exact cancellation failures and truncation flag status (CRTBLAS_FLAG_TRUNCATED)
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import struct
import sys
from fractions import Fraction
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import oracle  # noqa: E402
import oracle_f128 as of128  # noqa: E402


class Timing(ctypes.Structure):
    _fields_ = [
        ("split_ms", ctypes.c_double),
        ("gemm_ms", ctypes.c_double),
        ("reconstruct_ms", ctypes.c_double),
        ("total_gpu_ms", ctypes.c_double),
        ("total_wall_ms", ctypes.c_double),
        ("flags", ctypes.c_uint32),
        ("max_spread", ctypes.c_uint32),
    ]


class F128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


def load_lib():
    lib = ctypes.CDLL(str(ROOT / "build" / "libcrtblas.so"))
    lib.crtblas_create.argtypes = [ctypes.c_char_p]
    lib.crtblas_create.restype = ctypes.c_void_p
    lib.crtblas_destroy.argtypes = [ctypes.c_void_p]
    lib.crtblas_set_accuracy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.crtblas_dgemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(Timing),
    ]
    lib.crtblas_dgemm.restype = ctypes.c_int
    lib.crtblas_qgemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        F128,
        ctypes.POINTER(F128), ctypes.c_int64,
        ctypes.POINTER(F128), ctypes.c_int64,
        F128,
        ctypes.POINTER(F128), ctypes.c_int64,
        ctypes.POINTER(Timing),
    ]
    lib.crtblas_qgemm.restype = ctypes.c_int
    return lib


def ulp_diff_f64(got: float, exact: Fraction) -> float:
    ref = float(exact)
    if ref == 0.0:
        return 0.0 if got == 0.0 else float("inf")
    u = math.ulp(ref)
    return abs(float(Fraction(got) - exact)) / u


def report_fp64_case(lib, ctx, name: str, A: np.ndarray, B: np.ndarray) -> None:
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=np.float64)
    t = Timing()
    lib.crtblas_set_accuracy(ctx, 0)  # FAST (observe raw GPU behavior + flags)
    rc = lib.crtblas_dgemm(
        ctx, 101, 111, 111, M, N, K, 1.0,
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), K,
        B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N,
        0.0,
        C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N,
        ctypes.byref(t),
    )
    assert rc == 0
    _, cpu_crt = oracle.cpu_ozaki_dgemm(A, B)
    recon_bits = int(np.count_nonzero(C.view(np.uint64) != cpu_crt.view(np.uint64)))

    max_ulp = 0.0
    max_rel = 0.0
    max_comp_bw = 0.0
    max_norm_bw = 0.0
    cancel_fail = 0

    for i in range(M):
        row_inf = max(abs(Fraction(float(A[i, k]))) for k in range(K))
        for j in range(N):
            col_inf = max(abs(Fraction(float(B[k, j]))) for k in range(K))
            exact = sum(Fraction(float(A[i, k])) * Fraction(float(B[k, j])) for k in range(K))
            abs_dot = sum(abs(Fraction(float(A[i, k])) * Fraction(float(B[k, j]))) for k in range(K))
            err = abs(Fraction(float(C[i, j])) - exact)
            if exact == 0:
                if err != 0:
                    cancel_fail += 1
            else:
                rel = float(err / abs(exact))
                max_rel = max(max_rel, rel)
                max_ulp = max(max_ulp, ulp_diff_f64(float(C[i, j]), exact))
                if C[i, j] == 0.0 and exact != 0:
                    cancel_fail += 1
            if abs_dot > 0:
                max_comp_bw = max(max_comp_bw, float(err / abs_dot))
            if row_inf > 0 and col_inf > 0:
                max_norm_bw = max(max_norm_bw, float(err / (row_inf * col_inf)))

    # Check whether STRICT and ACCURATE trigger fallback
    C_tmp = np.zeros_like(C)
    lib.crtblas_set_accuracy(ctx, 1)
    rc_acc = lib.crtblas_dgemm(
        ctx, 101, 111, 111, M, N, K, 1.0,
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), K,
        B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N,
        0.0, C_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, None,
    )
    lib.crtblas_set_accuracy(ctx, 2)
    rc_str = lib.crtblas_dgemm(
        ctx, 101, 111, 111, M, N, K, 1.0,
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), K,
        B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N,
        0.0, C_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, None,
    )

    trunc = "YES" if (t.flags & 4) else "no"
    print(
        f"  {name:<30s} | recon_diff={recon_bits} | ulp={max_ulp:>8.2g} | rel={max_rel:>8.2e} | "
        f"comp_bw={max_comp_bw:>8.2e} | norm_bw={max_norm_bw:>8.2e} | cancel_fail={cancel_fail} | "
        f"spread={t.max_spread:>2d} trunc={trunc:<3s} | acc={'FB' if rc_acc==1 else 'GPU'} str={'FB' if rc_str==1 else 'GPU'}"
    )


def main() -> None:
    dev = sys.argv[1] if len(sys.argv) > 1 else "1080"
    lib = load_lib()
    ctx = lib.crtblas_create(dev.encode())
    assert ctx, f"Failed to open device {dev}"

    print(f"\n=== Independent Exact-Rational Accuracy Report (FP64, device={dev}) ===")
    rng = np.random.default_rng(7)

    # 1. Well-scaled uniform [0.5, 4.0] (spread <= 3 -> ZERO truncation, exact!)
    A1 = rng.uniform(0.5, 4.0, (16, 32)) * rng.choice([-1.0, 1.0], (16, 32))
    B1 = rng.uniform(0.5, 4.0, (32, 16)) * rng.choice([-1.0, 1.0], (32, 16))
    report_fp64_case(lib, ctx, "uniform [0.5,4] (spread<=3)", A1, B1)

    # 2. Standard normal N(0,1)
    A2 = rng.standard_normal((16, 32))
    B2 = rng.standard_normal((32, 16))
    report_fp64_case(lib, ctx, "gaussian N(0,1)", A2, B2)

    # 3. Varied row/col scales (2^-20..2^20), tight intra-row spread
    A3 = A1 * np.ldexp(np.ones(16), rng.integers(-20, 21, size=16))[:, None]
    B3 = B1 * np.ldexp(np.ones(16), rng.integers(-20, 21, size=16))[None, :]
    report_fp64_case(lib, ctx, "wide row/col scales (tight row)", A3, B3)

    # 4. Reviewer adversarial cancellation: A=[1, 2^-30+2^-56], B=[-2^-30, 1]
    A4 = np.array([[1.0, 2.0**-30 + 2.0**-56]], dtype=np.float64)
    B4 = np.array([[-(2.0**-30)], [1.0]], dtype=np.float64)
    report_fp64_case(lib, ctx, "reviewer cancel (spread=30)", A4, B4)

    # 5. Reviewer adversarial non-cancellation: A=[1, 2^-30+2^-56], B=[2^-30, 1]
    B5 = np.array([[2.0**-30], [1.0]], dtype=np.float64)
    report_fp64_case(lib, ctx, "reviewer anti-align (spread=30)", A4, B5)

    # 6. Reviewer within exact 3-bit headroom: A=[1, 2^-3+2^-55], B=[-2^-3, 1]
    A6 = np.array([[1.0, 2.0**-3 + 2.0**-55]], dtype=np.float64)
    B6 = np.array([[-(2.0**-3)], [1.0]], dtype=np.float64)
    report_fp64_case(lib, ctx, "near-cancel (spread=3 exact)", A6, B6)

    # 7. Exact cliff at spread=4: A=[1, 2^-4+2^-56], B=[-2^-4, 1]
    A7 = np.array([[1.0, 2.0**-4 + 2.0**-56]], dtype=np.float64)
    B7 = np.array([[-(2.0**-4)], [1.0]], dtype=np.float64)
    report_fp64_case(lib, ctx, "near-cancel cliff (spread=4)", A7, B7)

    lib.crtblas_destroy(ctx)


if __name__ == "__main__":
    main()
