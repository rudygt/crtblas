#!/usr/bin/env python3
"""Test the Cholesky factorizations (DPOTRF) that the shim runs on the GPU, with NumPy, and SciPy if it is installed.

Without the shim preloaded, this runs itself again with it, and compares what the shim logs with what must have run
on the GPU.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import scipy.linalg as sl
    from scipy.linalg.lapack import dpotrf
except ImportError:
    sl = None

SHIM = Path(__file__).resolve().parent.parent / "build" / "libcrtblas_shim.so"
MIN = 200  # CRTBLAS_MIN_CHOLESKY
rng = np.random.default_rng(12)
gpu = cpu = 0  # expected numbers of factorizations on the GPU, and of attempts that end on the CPU


def error(a, l):
    """Largest |A - L L^T|[i, j] / sqrt(A[i, i] A[j, j]), which LAPACK keeps at a few rounding errors."""
    n = len(a)
    rows = np.unique(np.r_[0, n - 1, rng.integers(0, n, 40)])
    d = np.sqrt(np.diag(a))
    s = (l / d[:, None]).astype(np.longdouble)
    return float(np.abs(s[rows] @ s.T - (a / d[:, None] / d)[rows]).max())


def kernel(n, length, noise):
    x = rng.uniform(size=(n, 3))
    r = ((x[:, None] - x[None]) ** 2).sum(-1)
    return np.exp(-r / (2 * length**2)) + noise * np.eye(n)


def wishart(n):
    g = rng.standard_normal((n, 2 * n))
    return g @ g.T / n


def check(name, a, limit=2e-14, on_gpu=True):
    """Factor A with NumPy, and with both triangles and unused elements around the matrix with SciPy."""
    global gpu
    n = len(a)
    before = a.copy()
    l = np.linalg.cholesky(a)
    runs = 1
    errors = [error(a, l)]
    assert np.array_equal(a, before) and not np.triu(l, 1).any()
    if sl:
        for lower in (True, False):
            pad = np.full((n + 7, n), 12345.0, order="F")
            pad[:n] = np.tril(a) if lower else np.triu(a)
            other = np.triu_indices(n, 1) if lower else np.tril_indices(n, -1)
            pad[other] = np.nan  # must be neither read nor written
            info = raw_dpotrf(pad, n, lower)
            assert info == 0, (name, lower, info)
            assert (pad[n:] == 12345.0).all() and np.isnan(pad[other]).all()
            x = pad[:n].copy()
            x[other] = 0
            errors.append(error(a, x if lower else x.T))
            runs += 1
    gpu += runs * on_gpu
    print(f"{name:34s} n={n:5d}  error {max(errors):.1e}")
    assert max(errors) <= limit, (name, errors)


def raw_dpotrf(a, n, lower):
    """DPOTRF of the first n rows of A, which scipy.linalg.lapack cannot do without a copy."""
    import ctypes as ct

    from scipy.linalg import cython_lapack

    capsule = cython_lapack.__pyx_capi__["dpotrf"]
    ct.pythonapi.PyCapsule_GetName.restype = ct.c_char_p
    ct.pythonapi.PyCapsule_GetName.argtypes = [ct.py_object]
    ct.pythonapi.PyCapsule_GetPointer.restype = ct.c_void_p
    ct.pythonapi.PyCapsule_GetPointer.argtypes = [ct.py_object, ct.c_char_p]
    signature = ct.pythonapi.PyCapsule_GetName(capsule)
    fn = ct.CFUNCTYPE(None, ct.c_char_p, ct.POINTER(ct.c_int), ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int))(
        ct.pythonapi.PyCapsule_GetPointer(capsule, signature)
    )
    info = ct.c_int(-99)
    fn(b"L" if lower else b"U", ct.byref(ct.c_int(n)), a.ctypes.data, ct.byref(ct.c_int(len(a))), ct.byref(info))
    return info.value


def check_fails(name, a, pivot):
    """A is not positive definite. LAPACK must find that, and see the original matrix."""
    global cpu
    try:
        np.linalg.cholesky(a)
        raise SystemExit(f"FAIL: {name} was accepted")
    except np.linalg.LinAlgError:
        cpu += 1
    if sl:
        for lower in (0, 1):
            f = np.asfortranarray(a)
            _, info = dpotrf(f, lower=lower, clean=0)
            assert info == pivot, (name, lower, info)
            cpu += 1
    print(f"{name:34s} n={len(a):5d}  fails as in LAPACK")


def borderline_pivots():
    """Duplicate row and column 1 across a block boundary, then perturb the last pivot in either direction."""
    a = np.eye(257)
    a[0, 1] = a[1, 0] = 0.02
    a[-1, :] = a[1, :]
    a[:, -1] = a[:, 1]
    results = []
    for d in (1.0, np.nextafter(1.0, 0.0), 1.0 + 1e-14):
        a[-1, -1] = d
        try:
            np.linalg.cholesky(a)
            results.append(0)
        except np.linalg.LinAlgError:
            results.append(len(a))
        if sl:
            for lower in (0, 1):
                _, info = dpotrf(a, lower=lower)
                results.append(info)
    return results


def main():
    global gpu, cpu
    check("too small for the GPU", wishart(MIN - 1), on_gpu=False)
    for n in (MIN, 255, 256, 257, 300, 512, 801):
        check("random", wishart(n))
    check("kernel", kernel(900, 0.3, 1e-6))
    check("kernel, nearly singular", kernel(900, 2.0, 1e-12))
    a = wishart(700)
    d = 10.0 ** rng.uniform(-140, 140, 700)
    check("rows of very different size", a * d[:, None] * d)
    d = 10.0 ** rng.uniform(-9, 9, 900)
    check("the same, nearly singular", kernel(900, 2.0, 1e-12) * d[:, None] * d)
    check("tiny", a * 2.0**-1000)
    check("identity", np.eye(600), limit=0)

    a = wishart(600)
    for i in (0, 100, 300, 599):  # in the first, the second and the last block
        b = a.copy()
        b[i, i] = -1.0
        check_fails(f"negative diagonal at {i}", b, i + 1)
        b[i, i] = 1e-3
        check_fails(f"indefinite at {i}", b, i + 1 if i else 2)
    b = a.copy()
    b[550, 20] = b[20, 550] = np.nan
    try:
        np.linalg.cholesky(b)
    except np.linalg.LinAlgError:
        pass
    cpu += 1

    pivots = borderline_pivots()
    cpu += len(pivots)
    print(f"Borderline pivots: {pivots}")

    x = np.linalg.solve(a, a[:, 0])  # DGESV, not DPOTRF
    assert abs(x[0] - 1) < 1e-10
    if sl:
        y = sl.cho_solve(sl.cho_factor(a), a[:, 0])
        assert np.abs(y - np.eye(600)[0]).max() < 1e-10
        gpu += 1

    # Products still work after a factorization, with their own accuracy mode
    p = rng.standard_normal((600, 600))
    assert np.abs(p @ a - np.einsum("ij,jk->ik", p, a)).max() < 1e-12
    print(f"EXPECTED gpu={gpu} cpu={cpu}")


def run(**env):
    env = {"LD_PRELOAD": str(SHIM), "CRTBLAS_VERBOSE": "1", "CRTBLAS_MIN_CHOLESKY": str(MIN)} | env
    res = subprocess.run([sys.executable, __file__], env=os.environ | env, capture_output=True, text=True, timeout=600)
    done = res.stderr.count("[crtblas] dpotrf(")
    refused = res.stderr.count("Fallback to CPU BLAS (dpotrf")
    if res.returncode != 0:
        sys.exit(f"FAIL {env}\n{res.stdout}\n{res.stderr}")
    return res.stdout, done, refused


if __name__ == "__main__":
    if "libcrtblas_shim" in os.environ.get("LD_PRELOAD", ""):
        main()
        sys.exit()
    out, done, refused = run()
    print(out, end="")
    # Different LAPACK builds can disagree at the rounding limit. Compare with this one without the shim.
    expected = borderline_pivots()
    if f"Borderline pivots: {expected}\n" not in out:
        sys.exit(f"FAIL: LAPACK without the shim returned {expected}")
    if f"EXPECTED gpu={done} cpu={refused}\n" not in out:
        sys.exit(f"FAIL: {done} factorizations on the GPU, {refused} refused")
    # The same checks must pass if the GPU takes none of the matrices: in STRICT mode, with a limit of 1 MB for GPU
    # buffers, and with a minimum size that is too large.
    for env, want in (
        ({"CRTBLAS_ACCURACY": "strict"}, (0, done + refused)),
        ({"CRTBLAS_MAX_BUFFER_MB": "1"}, (0, done + refused)),
        ({"CRTBLAS_MIN_CHOLESKY": "100000"}, (0, 0)),
    ):
        got = run(**env)[1:]
        if got != want:
            sys.exit(f"FAIL with {env}: (on the GPU, refused) is {got}, not {want}")
    print("CHOLESKY SHIM TEST PASS!" + ("" if sl else " (without SciPy)"))
