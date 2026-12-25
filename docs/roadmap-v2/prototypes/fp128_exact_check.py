"""Compare FP128 products with exact integers, also for K = 2048. The exact tests in tests/ stop at K = 96.

    python fp128_exact_check.py <crtblas library> <device> [<device> ...]

Checks 60 random elements of each product. The library is build/libcrtblas.so, or crtblas_eigh.dll on Windows.
"""
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tests"))
import oracle_f128 as oracle


class F128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


def random_matrix(rng, rows, cols):
    """Random signs and mantissas of 113 bits, and exponents from -8 to -1"""
    x = np.zeros((rows, cols, 2), dtype=np.uint64)
    x[..., 0] = rng.integers(0, 2**64, (rows, cols), dtype=np.uint64)
    x[..., 1] = rng.integers(0, 2**48, (rows, cols), dtype=np.uint64)
    x[..., 1] |= rng.integers(16375, 16383, (rows, cols)).astype(np.uint64) << np.uint64(48)
    x[..., 1] |= rng.integers(0, 2, (rows, cols)).astype(np.uint64) << np.uint64(63)
    return x


def scaled(vector, P):
    """The exponent and the P-bit integers of a row or column, as the library computes them"""
    exponent = max((int(hi) >> 48) & 0x7FFF for hi in vector[:, 1]) - 16382
    values = []
    for lo, hi in vector:
        lo, hi = int(lo), int(hi)
        mantissa = 1 << 112 | (hi & (1 << 48) - 1) << 64 | lo
        shift = ((hi >> 48) & 0x7FFF) - 16495 + P - exponent
        value = mantissa << shift if shift >= 0 else mantissa >> -shift
        values.append(-value if hi >> 63 else value)
    return exponent, values


def main():
    lib, size = ctypes.CDLL(str(pathlib.Path(sys.argv[1]).resolve())), ctypes.c_int64
    lib.crtblas_create.restype = ctypes.c_void_p
    lib.crtblas_create.argtypes = [ctypes.c_char_p]
    matrix = [ctypes.c_void_p, size]
    lib.crtblas_qgemm.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [size] * 3 + [F128] + matrix * 2 + [F128] + matrix + [ctypes.c_void_p]
    devices = {name: lib.crtblas_create(name.encode()) for name in sys.argv[2:]}
    rng, ok = np.random.default_rng(3), True
    for M, N, K in ((129, 97, 211), (200, 150, 512), (200, 150, 2048), (64, 64, 2000)):
        A, B, P = random_matrix(rng, M, K), random_matrix(rng, K, N), oracle.choose_scale_bits_f128(K)
        exact = {}
        for i, j in zip(rng.integers(M, size=60).tolist(), rng.integers(N, size=60).tolist()):
            (ea, a), (eb, b) = scaled(A[i], P), scaled(B[:, j], P)
            exact[i, j] = oracle.int_ldexp_f128_exact(sum(x * y for x, y in zip(a, b)), ea + eb - 2 * P)
        line = f"{M} x {N} x {K}:"
        for name, device in devices.items():
            C, one = np.zeros((M, N, 2), dtype=np.uint64), F128(0, 0x3FFF << 48)
            rc = lib.crtblas_qgemm(device, 101, 111, 111, M, N, K, one, A.ctypes.data, K, B.ctypes.data, N, F128(0, 0), C.ctypes.data, N, None)
            wrong = sum((int(C[e][0]), int(C[e][1])) != exact[e] for e in exact)
            ok &= rc == 0 and wrong == 0
            line += f"  {name}: {wrong} of {len(exact)} wrong" + (f" (error {rc})" if rc else "")
        print(line, flush=True)
    sys.exit(not ok)


main()
