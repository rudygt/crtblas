#!/usr/bin/env python3
"""Compares crtblas.solve with solutions that FLINT computes with 2500 bits. Needs python-flint.

  solve_check.py <device> <group>

Groups: conditioned (condition numbers from 1 to 1e35), named (Hilbert, Vandermonde and other well-known matrices),
scaled (rows, columns or entries of very different size) and singular (exactly singular matrices).

Errors are relative to the largest entry of x. If the columns of a differ in size, they are relative to the largest
of the terms a[:, j] * x[j] instead.
"""

import sys

import flint
import numpy as np

import crtblas
from crtblas import quad

flint.ctx.prec = 2500
powers = {}


def exact(x):
    """The entries of an FP128 array, without any rounding"""
    out = []
    for lo, hi in np.frombuffer(np.ascontiguousarray(x).tobytes(), dtype="<u8").reshape(-1, 2).tolist():
        exponent, digits = hi >> 48 & 0x7FFF, (hi & (1 << 48) - 1) << 64 | lo
        exponent, digits = (exponent, digits | 1 << 112) if exponent else (1, digits)
        if exponent not in powers:
            powers[exponent] = flint.arb(2) ** (exponent - 16383 - 112)
        out.append((-digits if hi >> 63 else digits) * powers[exponent])
    return out


def ten_to(exponents):
    return np.power(np.array(["10"], dtype=quad), np.asarray(exponents).astype(quad))


def conditioned(rng):
    rotation = lambda n: np.linalg.qr(rng.standard_normal((n, n)))[0]
    for n in (5, 60):
        for k in (0, 8, 14, 16, 18, 20, 24, 28, 30, 31, 32, 33, 35):
            for name, sizes in (
                ("evenly spread", np.linspace(0, 1, n)),
                ("one small", np.arange(n) == n - 1),
                ("one large", np.arange(n) > 0),
            ):
                yield f"{n} unknowns, condition number 1e{k}, {name}", (rotation(n) * ten_to(-k * sizes)) @ rotation(n)


def named(rng):
    for n in (3, 8, 12, 16, 20, 23, 26):
        i = np.arange(n).astype(quad)
        yield f"Hilbert {n}", 1 / (i[:, None] + i + 1)
    for n in (8, 16, 24, 32, 40):
        i = np.arange(n).astype(quad)
        yield f"Vandermonde {n}", ((i[:, None] + 1) / n) ** i
        yield f"Vandermonde transposed {n}", (((i[:, None] + 1) / n) ** i).T
    for n in (30, 60):
        points = np.arange(n).astype(quad) / (n - 1)
        for width in (3, 10, 20, 40):
            yield f"Gaussian kernel {n}, {width}", np.exp(-(((points[:, None] - points) * width) ** 2))
    for n in (20, 50, 80, 95, 110):
        yield f"Triangular {n}", np.eye(n) - np.triu(np.ones((n, n)), 1)
    for n in (30, 60, 90):
        growth = np.eye(n) - np.tril(np.ones((n, n)), -1)
        growth[:, -1] = 1
        yield f"Wilkinson {n}", growth
        kahan = np.eye(n) - np.cos(1.2) * np.triu(np.ones((n, n)), 1)
        yield f"Kahan {n}", np.sin(1.2) ** np.arange(n)[:, None] * kahan
    for n in (8, 14, 20, 26):
        pascal = np.ones((n, n)).astype(quad)
        for i in range(1, n):
            for j in range(1, n):
                pascal[i, j] = pascal[i - 1, j] + pascal[i, j - 1]
        yield f"Pascal {n}", pascal


def scaled(rng):
    normal = lambda n: rng.standard_normal((n, n)).astype(quad)
    for n in (4, 40):
        for d in (20, 80, 300, 1000):
            rows, columns = ten_to(rng.uniform(-d, d, (n, 1))), ten_to(rng.uniform(-d, d, n))
            yield f"{n} unknowns, rows and columns times up to 1e{d}", rows * normal(n) * columns
            yield f"{n} unknowns, rows times up to 1e{d}", rows * normal(n)
            yield f"{n} unknowns, columns times up to 1e{d}", normal(n) * columns
        yield f"{n} unknowns, every entry times up to 1e30", ten_to(rng.uniform(0, 30, (n, n))) * normal(n)
        for k in (12, 17, 20, 25, 29):
            a = normal(n)
            a[1] = a[0] + a[1] * ten_to([-k])
            yield f"{n} unknowns, two almost equal rows (1e-{k})", a
        yield f"{n} unknowns, permutation", np.eye(n)[rng.permutation(n)]
        yield f"{n} unknowns, diagonal", np.diag(ten_to(rng.uniform(-40, 40, n)))


def compare(gpu, name, a, rng):
    """Solve with several right-hand sides, one by one and together. Returns the errors, or None if solve refuses."""
    n = len(a)
    a = a.astype(quad)
    hardest = np.linalg.svd((a / np.abs(a).max()).astype(np.float64))[2][-1]  # the direction that is hardest to find
    x = np.stack([np.ones(n), np.where(np.arange(n) % 2, -1, 1), hardest], axis=1).astype(quad)
    units = np.eye(n)[:, [0, -1]] * [1, 1e200]
    with np.errstate(invalid="ignore"):  # numpy-quaddtype warns about very large numbers, although all are finite
        b = np.hstack([rng.standard_normal((n, 1)).astype(quad), a @ x, units.astype(quad), a[:, :1]])
    try:
        solutions = np.stack([gpu.solve(a, column) for column in b.T], axis=1), gpu.solve(a, b)
    except np.linalg.LinAlgError:
        return None
    want = flint.arb_mat(n, n, exact(a)).solve(flint.arb_mat(n, b.shape[1], exact(b))).tolist()
    sizes = exact(np.abs(a / np.abs(a).max(axis=1, keepdims=True)).max(axis=0))
    errors = []
    for solution in solutions:
        for got, right in zip(solution.T, zip(*want)):
            terms = [(abs((x - y).mid()) * size, abs(y.mid()) * size) for x, y, size in zip(exact(got), right, sizes)]
            errors.append(float(max(error for error, _ in terms) / max(term for _, term in terms)))
    return errors


def main():
    device, group = sys.argv[1:]
    rng = np.random.default_rng(7)
    with crtblas.Device(device) as gpu:
        if group == "singular":
            refused = 0
            for i in range(400):
                a = rng.integers(-99, 100, (n := (2, 3, 5, 20, 60)[i % 5], n))
                a[-1] = rng.integers(-9, 10, n - 1) @ a[:-1]  # a sum of the other rows, so there is no unique solution
                a = a[rng.permutation(n)] if i % 2 else a.T
                try:
                    gpu.solve(a, a.sum(axis=1) if i % 4 < 2 else rng.standard_normal(n))
                except np.linalg.LinAlgError:
                    refused += 1
            return print(f"singular: solve refused {refused} of 400 matrices")
        results = {name: compare(gpu, name, a, rng) for name, a in globals()[group](rng)}
    errors = [error for result in results.values() if result for error in result]
    print(f"{group}: {len(errors)} solutions. Largest error {max(errors):.1e}, median {np.median(errors):.1e}")
    for name, result in results.items():
        if result is None or max(result) > 3e-34:
            print(f"  {name}: {f'largest error {max(result):.1e}' if result else 'refused'}")


main()
