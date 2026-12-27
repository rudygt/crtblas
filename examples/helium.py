#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["crtblas[multiprecision]>=0.4"]
# ///
"""The energy of the helium atom, with more digits than FP128 has.

    python helium.py [number of functions, default 1000]

The two electrons are described by a sum of N functions exp(-a r1 - b r2 - c r12), where r1 and r2 are the distances
of the electrons from the nucleus, and r12 is the distance between them. The best sum follows from H x = E S x, with
two N x N matrices of integrals. The more functions, the better the energy E. But many functions are also almost
sums of the others, so both matrices become almost singular, and first FP64 and then FP128 is not enough.

V. I. Korobov did this in 1999: https://arxiv.org/abs/physics/9912052. The ranges of a, b and c are not optimized
here, so his energies are better for the same N.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import comb, factorial

import mpmath
import numpy as np

import crtblas

KNOWN = "-2.903724377034119598311159245194404"  # in atomic units
SHIFT = -2.9037244  # a little below the energy, so that H - SHIFT * S is positive definite
BITS = 256
F = 400  # integrals are whole numbers / 2^F
RANGES = [  # of a, b and c: near the nucleus, closer, and very close
    ((0.3, 2.2), (1.4, 2.4), (-0.1, 0.9)),
    ((1.0, 5.0), (1.5, 6.0), (0.0, 3.0)),
    ((2.0, 16.0), (2.0, 18.0), (0.0, 12.0)),
]


def functions(n):
    """a, b and c of each function, spread evenly over the ranges, as whole numbers / 2^20."""
    result = []
    for i in range(1, n + 1):
        parts = (np.modf(i * (i + 1) / 2 * np.sqrt(p))[0] for p in (2, 3, 5))
        result.append([round((lo + part * (hi - lo)) * 2**20) for part, (lo, hi) in zip(parts, RANGES[i % 3])])
    return result


def terms(l, m, n):
    """The integral of r1^(l-1) r2^(m-1) r12^(n-1) exp(-a r1 - b r2 - c r12), without a constant factor, is the sum of
    factor * X^(x+1) * Y^(y+1) * Z^(z+1), where X = 1 / (a + b), Y = 1 / (b + c) and Z = 1 / (c + a)."""
    result = {}
    for i in range(l + 1):
        for j in range(m + 1):
            for k in range(n + 1):
                x, y, z = i + j, m - j + k, l - i + n - k
                factor = comb(l, i) * comb(m, j) * comb(n, k) * factorial(x) * factorial(y) * factorial(z)
                result[x, y, z] = result.get((x, y, z), 0) + factor
    return [(factor, *key) for key, factor in result.items()]


# Overlap, attraction to the nucleus, repulsion of the electrons, and the two parts of the kinetic energy
OVERLAP, NUCLEUS_1, NUCLEUS_2, REPULSION = terms(1, 1, 1), terms(0, 1, 1), terms(1, 0, 1), terms(1, 1, 0)
KINETIC_1 = [(s * f, *key) for s, t in ((1, (2, 1, 0)), (1, (0, 1, 2)), (-1, (0, 3, 0))) for f, *key in terms(*t)]
KINETIC_2 = [(s * f, *key) for s, t in ((1, (1, 2, 0)), (1, (1, 0, 2)), (-1, (3, 0, 0))) for f, *key in terms(*t)]


def integrals(f, g):
    """<f|H|g> and <f|g>, times 2^F."""
    (a, b, c), (d, e, h) = f, g
    powers = []
    for total in a + d + b + e, b + e + c + h, c + h + a + d:
        inverse = (1 << (F + 20)) // total
        row = [inverse]
        for _ in range(4):
            row.append(row[-1] * inverse >> F)
        powers.append(row)
    X, Y, Z = powers

    def value(parts):
        return sum(factor * ((X[x] * Y[y] >> F) * Z[z] >> F) for factor, x, y, z in parts)

    s = value(OVERLAP)
    kinetic = 2 * (a * d + b * e + 2 * c * h) * s + (a * h + c * d) * value(KINETIC_1) + (b * h + c * e) * value(KINETIC_2)
    return (kinetic >> 42) - 2 * (value(NUCLEUS_1) + value(NUCLEUS_2)) + value(REPULSION), s


def matrix_rows(job):
    """Rows of the lower triangles of H and S. Exchanging the electrons must not change the wave function."""
    f, numbers = job
    result = []
    for i in numbers:
        pairs = [(integrals(f[i], g), integrals(f[i], (g[1], g[0], g[2]))) for g in f[: i + 1]]
        result.append([(p[0] + q[0], p[1] + q[1]) for p, q in pairs])
    return result


def matrices(n):
    f, jobs = functions(n), 64
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(matrix_rows, [(f, range(k, n, jobs)) for k in range(jobs)]))
    h, s = np.zeros((n, n), dtype=object), np.zeros((n, n), dtype=object)
    for k, part in enumerate(parts):
        for i, row in zip(range(k, n, jobs), part):
            h[i, : i + 1] = h[: i + 1, i] = [x for x, _ in row]
            s[i, : i + 1] = s[: i + 1, i] = [y for _, y in row]
    # Powers of two that bring the diagonal of S to about 1, for FP64 and FP128
    scale = np.array([1 << (F + 60 - s[i, i].bit_length()) // 2 for i in range(n)], dtype=object)
    return h * scale * scale[:, None] >> 60, s * scale * scale[:, None] >> 60


def energy(h, s, solve):
    """Inverse iteration: solving (H - SHIFT S) x_new = S x again and again brings out the lowest state."""
    top, bottom = SHIFT.as_integer_ratio()
    matrix = h - (s * top) // bottom
    x = np.full(len(h), 1 << 200, dtype=object)
    for _ in range(2):
        right = s @ x
        y = solve(matrix, right)
        largest = max(abs(y))
        x = np.array([int(mpmath.ldexp(v / largest, 200)) for v in y], dtype=object)
    return mpmath.mpf(x @ (h @ x)) / mpmath.mpf(x @ (s @ x))


def in_quad(matrix, right):
    """The same with crtblas.solve, in FP128."""

    def convert(values, bits):
        result = np.zeros(values.shape, dtype=crtblas.quad)
        for _ in range(3):  # FP64 takes 53 bits at a time
            part = values.astype(np.float64)
            result += part.astype(crtblas.quad) * 2.0**-bits
            values = values - np.vectorize(int, otypes=[object])(part)
        return result

    x = crtblas.solve(convert(matrix, F), convert(right[:, None], F + 200))[:, 0]
    return np.array([mpmath.mpf(float(v)) + mpmath.mpf(float(v - float(v))) for v in x], dtype=object)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    mpmath.mp.prec = BITS  # otherwise, mpmath rounds to 53 bits
    start = time.perf_counter()
    h, s = matrices(n)
    print(f"{n} functions, matrices computed in {time.perf_counter() - start:.1f} s")
    print(f"known      {KNOWN}")
    for name, solve in ("FP128", in_quad), (f"{BITS} bits", lambda a, b: crtblas.solve_spd(a, b, BITS)):
        start = time.perf_counter()
        try:
            e = energy(h, s, solve)
        except np.linalg.LinAlgError as error:
            print(f"{name:10} {error}")
            continue
        print(f"{name:10} {mpmath.nstr(e, 28)}  off by {mpmath.nstr(e - mpmath.mpf(KNOWN), 2)}, {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
