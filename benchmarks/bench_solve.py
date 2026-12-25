#!/usr/bin/env python3
"""Time for the solution of a linear system with about 34 correct digits: crtblas.solve, FLINT and mpmath.

  bench_solve.py <device> <tools> <N>,<N>,...     tools: crtblas, flint and mpmath, separated by commas

The matrices have a condition number of 1e20, so FP64 gets no digit right. FLINT and mpmath need 192 bits for a
result that is as exact as that of crtblas. All results are compared with FLINT at 320 bits.
Needs python-flint, mpmath and gmpy2.
"""

import sys
import time

import flint
import mpmath
import numpy as np

import crtblas
from crtblas import quad

BITS, REFERENCE, SHIFT = 192, 320, 600


def integers(x):
    """The entries of an FP128 array times 2^SHIFT, exactly"""
    words = np.frombuffer(np.ascontiguousarray(x).tobytes(), dtype="<u8").reshape(-1, 2).tolist()
    parts = ((-1 if hi >> 63 else 1, hi >> 48 & 0x7FFF, (hi & (1 << 48) - 1 | 1 << 48) << 64 | lo) for lo, hi in words)
    return [sign * (m << e - 16383 - 112 + SHIFT) if e else 0 for sign, e, m in parts]


def best(function, seconds=3):
    times, begin = [], time.perf_counter()
    while not times or len(times) < 5 and time.perf_counter() - begin < seconds:
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times), result


def error(x, want):
    """x and want: lists of flint.arb"""
    return float(max(abs((a - b).mid()) for a, b in zip(x, want)) / max(abs(b.mid()) for b in want))


device, tools = sys.argv[1], sys.argv[2].split(",")
for n in map(int, sys.argv[3].split(",")):
    rng = np.random.default_rng(n)
    u, v = (np.linalg.qr(rng.standard_normal((n, n)))[0] for _ in range(2))
    sizes = np.power(np.array(["1e-20"], dtype=quad), np.linspace(0, 1, n).astype(quad))
    b = rng.standard_normal(n).astype(quad)
    with crtblas.Device(device) as gpu:
        a = gpu.matmul(u.astype(quad) * sizes, v)
        if "crtblas" in tools:
            gpu.solve(a, b)
            seconds_crtblas, x_crtblas = best(lambda: gpu.solve(a, b))
            name = gpu.info.name
    flint.ctx.threads, flint.ctx.prec = 16, 2 * SHIFT
    unit = flint.arb(2) ** -SHIFT
    exact = lambda x: [flint.arb(i) * unit for i in integers(x)]
    A, B = flint.arb_mat(n, n, exact(a)), flint.arb_mat(n, 1, exact(b))
    flint.ctx.prec = REFERENCE
    want = [r[0] for r in A.solve(B, algorithm="approx").tolist()]
    if "crtblas" in tools:
        flint.ctx.prec = 2 * SHIFT
        print(f"N = {n:4}, {name}: {seconds_crtblas:.3f} s, error {error(exact(x_crtblas), want):.0e}", flush=True)
    if "flint" in tools:
        flint.ctx.prec = BITS
        seconds, x = best(lambda: A.solve(B, algorithm="approx"))
        flint.ctx.prec = REFERENCE
        size = error([r[0] for r in x.tolist()], want)
        print(f"N = {n:4}, FLINT, {BITS} bits, 16 threads: {seconds:.3f} s, error {size:.0e}", flush=True)
    if "mpmath" in tools:
        mpmath.mp.prec = BITS
        value = lambda i: mpmath.ldexp(mpmath.mpf(i), -SHIFT)
        entries = [value(i) for i in integers(a)]
        A = mpmath.matrix([entries[i * n:(i + 1) * n] for i in range(n)])
        B = mpmath.matrix([value(i) for i in integers(b)])
        seconds, x = best(lambda: mpmath.lu_solve(A, B), 0)
        flint.ctx.prec = REFERENCE
        got = [flint.arb(mpmath.nstr(x[i], 60)) for i in range(n)]
        print(f"N = {n:4}, mpmath, {BITS} bits: {seconds:.3f} s, error {error(got, want):.0e}", flush=True)
