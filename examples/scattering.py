"""Light scattering by spheroids and cylinders for which FP64 has too few digits (T-matrix method).

    from scattering import Scatterer

    ice = Scatterer(radius=15.0, wavelength=3.14, m=1.311, axis_ratio=3)  # a flat ice crystal
    S, Z = ice.get_SZ()  # amplitude matrix and phase matrix
    extinction, scattering = ice.random_cross_sections()  # averages over all orientations

Names, angles and signs are those of pytmatrix. See docs/scattering.md.
"""

import functools
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import crtblas

quad = crtblas.quad

# Complex numbers. NumPy has no complex FP128, so z[0] is the real part and z[1] the imaginary part.


def times(a, b):
    return np.stack([a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]])


def reciprocal(a):
    size = a[0] * a[0] + a[1] * a[1]
    return np.stack([a[0] / size, -a[1] / size])


# Special functions in FP128


@functools.lru_cache(maxsize=32)
def gauss(n, count):
    """The first `count` of the n points of Gauss-Legendre integration from 1 down to -1, and their weights."""
    x = np.cos(math.pi * (np.arange(count) + 0.75) / (n + 0.5))
    for step in range(6):  # Newton's method, three steps in FP64 and then in FP128
        x = x.astype(quad) if step == 3 else x
        before, p = np.ones_like(x), x
        for k in range(2, n + 1):
            before, p = p, ((2 * k - 1) * x * p - (k - 1) * before) / k
        slope = n * (x * p - before) / (x * x - 1)
        if step < 5:
            x = x - p / slope
    return x, 2 / ((1 - x * x) * slope * slope)


def regular(order, z):
    """Riccati-Bessel functions z j_n(z) and their derivatives for n = 1 ... order."""
    size = max(order, float(np.sqrt(z[0] * z[0] + z[1] * z[1]).max()))
    over = reciprocal(z)
    ratio, ratios = np.zeros_like(z), {}
    for n in range(int(size + 12 * math.sqrt(size) + 30), 0, -1):  # downwards, because upwards is unstable
        ratio = reciprocal((2 * n + 1) * over - ratio)  # function n / function n - 1
        if n <= order:
            ratios[n] = ratio
    sin = np.stack([np.sin(z[0]) * np.cosh(z[1]), np.cos(z[0]) * np.sinh(z[1])])
    cos = np.stack([np.cos(z[0]) * np.cosh(z[1]), -np.sin(z[0]) * np.sinh(z[1])])
    # Two formulas for n = 1: one loses digits where z is small, the other one where sin is close to 0.
    direct = (np.abs(z[0]) >= 1) & (np.abs(sin[0]) + np.abs(sin[1]) < np.abs(cos[0]) + np.abs(cos[1]))
    f = [sin, np.where(direct, times(sin, over) - cos, times(sin, ratios[1]))]
    for n in range(2, order + 1):
        f.append(times(f[-1], ratios[n]))
    slopes = [f[n - 1] - n * times(f[n], over) for n in range(1, order + 1)]
    return np.stack(f[1:], axis=1), np.stack(slopes, axis=1)


def irregular(order, x):
    """Riccati-Bessel functions x y_n(x) and their derivatives for n = 1 ... order."""
    f = [np.sin(x), -np.cos(x)]  # n = -1 and 0
    for n in range(1, order + 1):
        f.append((2 * n - 1) / x * f[-1] - f[-2])
    slopes = [f[n] - n * f[n + 1] / x for n in range(1, order + 1)]
    return np.stack(f[2:]), np.stack(slopes)


def angular(m, order, cos, sin, first):
    """Wigner functions d(n, 0, m) and their derivatives, for n = max(m, 1) ... order. first is the one for n = m."""
    n = np.arange(m, order + 2)
    root = np.sqrt((n * n - m * m).astype(quad))
    d, slopes = [np.zeros_like(cos), first], []
    for n in range(m, order + 1):
        d.append(((2 * n + 1) * cos * d[-1] - root[n - m] * d[-2]) / root[n - m + 1])
        slopes.append((n * cos * d[-2] - root[n - m] * d[-3]) / sin)
    skip = 0 if m else 1
    return np.stack(d[1 + skip : -1]), np.stack(slopes[skip:])


# Shapes: points on the upper half of the surface. Each function gives the cosine and sine of the angle from the axis,
# the distance from the center, its derivative by the angle, and the weights. a and c are half of the width and height.


def spheroid(points, a, c):
    x, w = gauss(2 * points, points)
    ratio = float(a / c)
    if ratio != 1:  # another variable of integration, because the usual one needs many points for flat and long shapes
        f, slope, k = np.sin, np.cos, math.acos(min(ratio, 1))
        if ratio > 1:
            f, slope, k = np.sinh, np.cosh, math.acosh(ratio)
        k = np.full_like(x[:1], k)
        x, w = f(k * x) / f(k), w * k * slope(k * x) / f(k)
    sin = np.sqrt((1 - x) * (1 + x))
    r = 1 / np.sqrt((sin / a) ** 2 + (x / c) ** 2)
    return x, sin, r, r**3 * sin * x * (1 / (c * c) - 1 / (a * a)), w


def cylinder(points, a, c):
    top = round(points * min(max(float(a / (a + c)), 0.15), 0.85))
    side = points - top
    edge = c / np.sqrt(a * a + c * c)  # cosine of the angle to the edge
    x, w = gauss(top, top)
    x = (1 + edge) / 2 + (1 - edge) / 2 * x
    sin = np.sqrt((1 - x) * (1 + x))
    on_top = x, sin, c / x, c * sin / (x * x), (1 - edge) / 2 * w
    angle, w = gauss(2 * side, side)  # on the side, integrate over the angle instead of its cosine
    angle, w = np.arcsin(edge) * angle, np.arcsin(edge) * w
    x, sin = np.sin(angle), np.cos(angle)
    on_side = x, sin, a / sin, -a * x / (sin * sin), w * sin
    return tuple(np.concatenate(pair) for pair in zip(on_top, on_side))


# T-matrix


def exponents(x, axis):
    """The power of two closest to the largest entry of each row (axis 2) or column (axis 1) of a complex matrix."""
    return np.rint(np.log2(np.abs(x).max(axis=(0, axis))).astype(np.float64)).astype(np.int32)


@np.errstate(invalid="ignore")  # numpy-quaddtype sets this flag for some correct results
def divide(p, q, gpu=None):
    """p / q for complex matrices, rounded to FP64. Without a gpu, all of it is computed in FP64."""
    n = len(q[0])
    if gpu:
        double = np.block([[q[0], q[1]], [-q[1], q[0]]])
        x = gpu.solve(double.T, np.hstack(list(p)).T).T.astype(np.float64)
        return x[:, :n] + 1j * x[:, n:]
    p, q = (x[0].astype(np.float64) + 1j * x[1].astype(np.float64) for x in (p, q))
    rows = np.abs(q).max(axis=1)
    q = q / rows[:, None]
    columns = np.abs(q).max(axis=0)
    return np.linalg.solve((q / columns).T, (p / columns).T).T / rows


class Integrals:
    """Integrals over the surface of a particle. Lengths are in units of wavelength / 2 pi.

    The formulas are those of Somerville, Auguie and Le Ru, Optics Letters 36, 3482 (2011).
    """

    def __init__(self, gpu, surface, index, order):
        self.gpu, self.order = gpu, order
        self.cos, self.sin, x, slope, self.weight = cos, sin, x, slope, weight = surface
        self.n = n = np.arange(1, order + 1)
        self.a = a = (n * (n + 1)).astype(quad)[:, None]
        gap = a - a.T + np.eye(order).astype(quad)
        self.factor = (1 - np.eye(order)).astype(quad) / gap
        first = [np.ones_like(cos)]
        for m in range(1, order + 1):
            first.append(first[-1] * np.sqrt((2 * m - 1) / (2 * m * np.ones_like(cos[:1]))) * sin)
        self.first = first

        s = np.array([index.real, index.imag]).astype(quad)[:, None, None]
        contrast = times(s, s) - np.array([1, 0]).astype(quad)[:, None, None]  # index^2 - 1
        over = reciprocal(contrast)
        outside, outside_slope = regular(order, np.stack([x, np.zeros_like(x)]))
        y, y_slope = irregular(order, x)
        # [regular or irregular, n, point]
        z, z_slope = np.stack([outside[0], y]), np.stack([outside_slope[0], y_slope])
        f, f_slope = regular(order, np.stack([s[0, 0] * x, s[1, 0] * x]))  # [real or imaginary, n, point]

        # crtblas keeps 120 bits below the largest entry of a row, but the functions vary like distance^n along a row.
        # So move half of that from one factor of the products to the other, with a power of two for each point.
        move = np.ldexp(np.ones_like(x), np.rint(order / 2 * np.log2(x.astype(np.float64))).astype(np.int32))
        ws = weight * slope
        g = times(reciprocal(s), a * ws / (x * x) * f)
        self.outside = [value * move for value in (a * z, z, a * z_slope, z_slope)]
        self.inside = [value / move for value in (ws * f, ws * f_slope, g, ws / sin * f_slope, ws / sin * f)]
        self.inside += [a * value for value in self.inside[:2]]

        self.diagonal = []
        for k in range(2):
            u, v = weight * z_slope[k] * f, weight * z[k] * f_slope
            self.diagonal.append([times(over, times(s, v) - u), times(over, times(s, u) - v), z[k] * g])

    @np.errstate(invalid="ignore")  # as above
    def groups(self, m):
        """Matrices P and Q for the two groups of waves that don't mix, because the particle has a mirror plane.

        For each group: the orders n of the waves, how many of them are of the first kind, P, Q, and the powers of two
        by which P / Q must be multiplied.
        """
        first = max(m, 1)
        size, i = self.order - first + 1, slice(first - 1, None)
        d, tau = angular(m, self.order, self.cos, self.sin, self.first[m])

        def product(rows, columns):
            """[regular or irregular, row, real or imaginary, column]"""
            p = np.concatenate([(f * r[:, i]).reshape(2 * size, -1) for f, r in rows], axis=1)
            q = np.concatenate([(f * r[:, i]).reshape(2 * size, -1) for f, r in columns], axis=1)
            return self.gpu.matmul(p, q.T).reshape(2, size, 2, size)

        z, inside = self.outside, self.inside
        n11 = product([(d, z[0]), (tau, z[1])], [(tau, inside[0]), (d, -inside[5])])
        n22 = product([(d, z[2]), (d, z[0]), (tau, z[3]), (tau, z[0])],
                      [(tau, inside[1]), (tau, inside[2]), (d, -inside[6]), (d, -inside[2])])  # fmt: skip
        if m:
            n12 = m * product([(d, z[1])], [(d, inside[3])])
            n21 = m * product([(d, z[3])], [(d, inside[4])])
        else:
            n12 = n21 = np.zeros_like(n11)
        pi = m * d / self.sin
        both, mixed = pi * pi + tau * tau, d * tau
        diagonal1 = np.stack([(both * u[:, i]).sum(axis=2) for u, _, _ in self.diagonal])
        diagonal2 = np.stack([(both * v[:, i] + mixed * w[:, i]).sum(axis=2) for _, v, w in self.diagonal])
        factor = self.factor[i, i]

        def part(x, rows, columns):
            return x[:, rows][:, :, :, columns].transpose(0, 2, 1, 3)

        groups = []
        for parity in range(2):
            i1, i2 = np.arange(parity, size, 2), np.arange(1 - parity, size, 2)
            half, diag = len(i1), np.arange(size)
            x = np.empty((2, 2, size, size), dtype=quad)  # [regular or irregular, real or imaginary, row, column]
            x[:, :, :half, :half] = part(n11, i1, i1) * factor[np.ix_(i1, i1)]
            x[:, :, :half, half:] = part(n12, i1, i2)
            x[:, :, half:, :half] = -part(n21, i2, i1)
            x[:, :, half:, half:] = -part(n22, i2, i2) * factor[np.ix_(i2, i2)]
            x[:, :, diag[:half], diag[:half]] = diagonal1[:, :, i1]
            x[:, :, diag[half:], diag[half:]] = diagonal2[:, :, i2]
            p, u = x
            q = np.stack([p[0] - u[1], p[1] + u[0]])  # P + i U
            # Many entries are outside the range of FP64. The same factors for the columns of both don't change P / Q.
            over, under = exponents(p, 2)[:, None], exponents(q, 2)[:, None]
            p, q = np.ldexp(p, -over), np.ldexp(q, -under)
            columns = exponents(q, 1)
            n = first + np.concatenate([i1, i2])
            groups.append((n, half, np.ldexp(p, -columns), np.ldexp(q, -columns), over - under.T))
        return groups


def minus(t, smaller):
    """The difference between T-matrices of different orders."""
    size, k = len(t) // 2, len(smaller) // 2
    i = np.r_[:k, size : size + k]
    t = t.copy()
    t[i[:, None], i] -= smaller
    return t


def norm(x):
    """Like np.linalg.norm, but that one starts threads for large arrays, which slow down the threads here."""
    return math.sqrt((x.real**2 + x.imag**2).sum())


def angles(order, theta):
    """The functions pi = m d / sin and tau = d' of all waves at one angle, in FP64: [n - 1, m]."""
    cos, sin = math.cos(theta), math.sin(theta)
    m = np.arange(order + 1)
    over, tau = np.zeros((order + 1, order + 1)), np.zeros((order + 1, order + 1))  # over is d / sin
    first = math.sqrt(0.5)
    for n in range(1, order + 1):
        k = m[1 : n + 1]
        root, last_root = np.sqrt(n * n - k * k), np.sqrt((n - 1) ** 2 - k[:-1] ** 2)
        over[n, 1:n] = ((2 * n - 1) * cos * over[n - 1, 1:n] - last_root * over[n - 2, 1:n]) / root[:-1]
        over[n, n] = first
        first *= math.sqrt((2 * n + 1) / (2 * n + 2)) * sin
        tau[n, 1 : n + 1] = n * cos * over[n, 1 : n + 1] - root * over[n - 1, 1 : n + 1]
        tau[n, 0] = -math.sqrt(n * (n + 1)) * sin * over[n, 1]
    return m * over[1:], tau[1:]


def circular(order, theta):
    """Wigner functions d(n, 1, m) and d(n, -1, m) of one angle: [first or second, n - 1, m + order]."""
    n, m = np.arange(1, order + 1), np.arange(1, order + 1)
    pi, tau = (x / np.sqrt(n * (n + 1))[:, None] for x in angles(order, theta))
    plus, minus = pi + tau, pi - tau
    sign = (-1.0) ** (m + 1)
    return np.stack([np.hstack([(sign * minus[:, 1:])[:, ::-1], plus]), np.hstack([(sign * plus[:, 1:])[:, ::-1], minus])])


def rotations(order, beta):
    """Wigner functions d(n, k, m) of one angle for n = 1 ... order, each a matrix for k and m = -n ... n."""
    m = np.arange(-order, order + 1)
    cos, log_cos, log_sin = math.cos(beta), math.log(math.cos(beta / 2)), math.log(math.sin(beta / 2))
    logs = np.concatenate([[0], np.cumsum(np.log(np.arange(1, 2 * order + 1)))])  # of the factorials
    before, now = np.zeros((2, 2 * order + 1, 2 * order + 1))
    before[order, order], now[order, order] = 1, cos
    for n in range(1, order + 1):
        i = slice(order - n, order + n + 1)
        k = m[i]
        if n > 1:  # from n - 1 and n - 2
            j, l = slice(order - n + 1, order + n), m[order - n + 1 : order + n]
            root, last = np.sqrt(n * n - l * l), np.sqrt((n - 1) ** 2 - l * l)
            x = (2 * n - 1) * (n * (n - 1) * cos - l[:, None] * l) * now[j, j] - n * last[:, None] * last * before[j, j]
            before[j, j] = x / ((n - 1) * root[:, None] * root)
            before, now = now, before
        edge = np.exp((logs[2 * n] - logs[n + k] - logs[n - k]) / 2 + (n + k) * log_cos + (n - k) * log_sin)
        sign = (-1.0) ** (n - k)
        now[order + n, i], now[i, order + n] = sign * edge, edge
        now[order - n, i], now[i, order - n] = edge[::-1], (sign * edge)[::-1]
        yield now[i, i]


class ConvergenceError(ArithmeticError):
    """Keep the last diagnostics available to callers running particle surveys."""

    def __init__(self, message, order, error, points):
        super().__init__(message)
        self.order, self.error, self.points = order, error, points


class TMatrix:
    """T-matrix of a particle, one complex FP64 matrix for each m = 0 ... order.

    surface(points) gives the points, radius is the largest distance from the center, and edges is True if the surface
    has edges. The order grows until the matrix is accurate enough. All lengths are in units of wavelength / 2 pi.
    """

    def __init__(self, gpu, surface, radius, index, accuracy, density=2, edges=False):
        self.gpu, self.accuracy, self.edges, root = gpu, accuracy, edges, radius ** (1 / 3)
        start, inside = int(radius + 2 * root + 1), min(abs(index), 10) * radius
        order = int(max(radius + (3.5 - 0.8 * math.log10(accuracy)) * root + 4, 0.6 * inside))
        limit = max(order, int(1.2 * inside)) + 100
        best = math.inf, 0
        while True:
            self.integrals = Integrals(gpu, surface(density * order + 16), index, order)
            found = self.search(range(int(0.7 * start) if edges else start, order + 1), min(best[0], 0.3))
            best = min(best, found)
            if best[0] < accuracy:
                break
            if order == limit or found[0] > 3 * best[0]:  # larger orders only make it worse
                precision = "FP64" if quad is np.float64 else "FP128"
                reason = f"no result up to order {limit}" if order == limit else f"{precision} is not enough"
                message = f"{reason}: the smallest error is {best[0]:.0e}, at order {best[1]}"
                raise ConvergenceError(message, best[1], best[0], None)
            start, order = order, min(order * (6 if edges else 5) // 4 + 2, limit)
        self.error, self.order = best
        self.points = len(self.integrals.cos)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            self.parts, errors = zip(*pool.map(self.part, range(self.order + 1)))
        del self.integrals
        self.weights = [1 + (m > 0) for m in range(self.order + 1)]  # m and -m
        total = math.sqrt(sum(w * e * e for w, e in zip(self.weights, errors)))
        self.error = max(self.error, total / self.size(self.parts), 1e-15)
        if not self.error <= 3 * accuracy:
            message = f"the error at order {self.order} is {self.error:.0e}"
            raise ConvergenceError(message, self.order, self.error, self.points)

    @staticmethod
    def size(parts):
        return math.sqrt(sum((1 + (m > 0)) * norm(t) ** 2 for m, t in enumerate(parts)))

    def search(self, orders, last):
        """The first order at which the parts for m = 0 and 1 are accurate enough, or else the best, after its error.

        First with the FP64 solver, and then with the one for FP128, unless FP64 already improves the last error.
        The error is what the matrices lack to be symmetric, as they must be, or their change since the last order, or
        the change of the extinction and scattering, whichever is largest. For particles with edges, the error falls
        only like 1 / order^2.2, or 1 / order^1.3 if they absorb much light, and it also goes up and down. So this
        takes twice the largest change since any order between 0.7 and 0.8 of the current one.
        """
        both = [self.integrals.groups(m) for m in (0, 1)]
        f64 = np.float64
        rounded = [[(n, half, p.astype(f64), q.astype(f64), power) for n, half, p, q, power in x] for x in both]
        errors = [(math.inf, 0)]
        for groups, gpu, step in (rounded, None, 2), (both, self.gpu, 2 + len(orders) // 8):  # FP128 is slower
            done = []
            for order in orders[::-step][::-1]:
                now, asymmetry = zip(*(self.solve(x, m, order, gpu) for m, x in enumerate(groups)))
                size, light = self.size(now), self.light(now)
                before = [x for x in done if 0.7 <= x[0] / order <= 0.8] if self.edges else done[-1:]
                if before:
                    changes = [self.size([minus(t, smaller) for t, smaller in zip(now, x[1])]) / size for x in before]
                    changes += [np.abs(x[2] / light - 1).max() for x in before]
                    lack = math.hypot(asymmetry[0], math.sqrt(2) * asymmetry[1]) / size
                    errors.append((max(lack, max(changes) * (2 if self.edges else 1)), order))
                    if errors[-1][0] < self.accuracy:
                        self.allowed = self.accuracy * size / (10 if gpu else 1)  # for part()
                        return errors[-1]
                done.append((order, now, light))
            if min(errors)[1] == orders[-1] and min(errors)[0] < last:
                break  # the error still falls, so this needs a larger order and not the FP128 solver
        return min(errors)

    def part(self, m):
        """The matrix for one m, and its error: what it lacks to be symmetric, or its change since the last order."""
        groups = self.integrals.groups(m)
        t, lack = self.solve(groups, m, self.order)
        smaller, _ = self.solve(groups, m, max(self.order - 2, m - 1, 0))
        error = max(lack, norm(minus(t, smaller)))
        if error <= self.allowed:
            return t, error
        return self.solve(groups, m, self.order, self.gpu)  # FP64 may have too few digits for this system

    @staticmethod
    def solve(groups, m, order, gpu=None):
        """The matrix for one m up to an order, and what it lacks to be symmetric."""
        first = max(m, 1)
        size = order - first + 1
        t = np.zeros((2 * size, 2 * size), dtype=complex)
        try:
            for n, half, p, q, power in groups:
                keep = np.flatnonzero(n <= order)
                where = n[keep] - first + size * (keep >= half)
                if len(keep):
                    x = divide(p[:, keep[:, None], keep], q[:, keep[:, None], keep], gpu)
                    t[where[:, None], where] = -x * np.ldexp(1.0, power[keep[:, None], keep])
        except np.linalg.LinAlgError:
            return t + 1, math.inf
        n = np.arange(first, order + 1)
        unit = np.concatenate([np.full(size, 1j), np.ones(size)]) * np.tile(np.sqrt((2 * n + 1) / (n * (n + 1))), 2)
        t = unit[:, None] * t / unit
        sign = np.repeat([1, -1], size)
        return t, norm(t - sign[:, None] * t.T * sign)

    @staticmethod
    def light(parts):
        """Extinction (all light that the particle removes) and scattering, averaged over all orientations."""
        extinction = -sum((1 + (m > 0)) * np.trace(t).real for m, t in enumerate(parts))
        return 2 * math.pi * np.array([extinction, TMatrix.size(parts) ** 2])

    def waves(self, theta):
        """What the waves have along theta and phi in a direction: [component, wave], for each m."""
        n = np.arange(1, self.order + 1)
        unit = np.sqrt((2 * n + 1) / (n * (n + 1)))[:, None] * 1j ** (n[:, None] % 4)
        pi, tau = (unit * x for x in angles(self.order, theta))
        for m in range(self.order + 1):
            p, t = pi[max(m, 1) - 1 :, m], tau[max(m, 1) - 1 :, m]
            yield np.block([[p, t], [t, p]])

    def amplitude(self, incident, scattered):
        """Amplitude matrix for two directions, given by their angles theta and phi in the frame of the particle."""
        s, turn = 0, scattered[1] - incident[1]
        for m, (t, u, v) in enumerate(zip(self.parts, self.waves(incident[0]), self.waves(scattered[0]))):
            cos, sin = math.cos(m * turn), math.sin(m * turn)
            s = s - 1j * self.weights[m] * np.array([[cos, sin], [-sin, cos]]) * (v.conj() @ t @ u.T)
        return s

    def scattered(self, theta):
        """All scattered light for incident light along theta and phi, for an angle theta from the axis."""
        waves = zip(self.weights, self.parts, self.waves(theta))
        return 4 * math.pi * sum(w * (np.abs(t @ u.T) ** 2).sum(axis=0) for w, t, u in waves)

    def random_phase_matrices(self, directions):
        """Phase matrices for the angles between incident and scattered light, averaged over all orientations.

        Each orientation has an angle beta between the axis and the incident light, and another one around the light.
        This rotates the scattered waves into the frame of the light, where the average over the second angle is a sum
        over m, and integrates over beta with enough points for an exact result. Light is split into its two circular
        polarizations: + and - are sums and differences of the two components, and of the two kinds of waves.
        """
        n = np.arange(1, self.order + 1)
        unit = np.sqrt(2 * n + 1) * 1j ** (n % 4)
        split = []  # for each m: the matrices from + to +, + to -, - to + and - to -
        for t in self.parts:
            half = len(t) // 2
            a, b, c, d = t[:half, :half], t[:half, half:], t[half:, :half], t[half:, half:]
            split.append([(a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2])
        out = np.stack([circular(self.order, theta) for theta in directions], axis=1)  # [+ or -, direction, n, m]

        def average(beta, weight):
            """Sums over one beta of products of amplitudes, for incident light of + polarization."""
            plus, minus = circular(self.order, beta)[:, :, self.order :]
            waves = np.zeros((2, self.order, 2 * self.order + 1), dtype=complex)  # [+ or -, n, m]
            for m, (pp, pm, mp, mm) in enumerate(split):
                i, sign = slice(max(m, 1) - 1, None), (-1) ** (m + 1)
                u, v = unit[i] * plus[i, m], unit[i] * minus[i, m] * sign
                waves[:, i, self.order + m] = pp @ u, pm @ u
                if m:
                    waves[:, i, self.order - m] = mm @ v, mp @ v
            for k, turn in enumerate(rotations(self.order, beta)):
                i = slice(self.order - k - 1, self.order + k + 2)
                x = waves[:, k, i]
                x = turn @ np.stack([x[0].real, x[0].imag, x[1].real, x[1].imag], axis=1)
                waves[:, k, i] = unit[k].conj() * np.stack([x[:, 0] + 1j * x[:, 1], x[:, 2] + 1j * x[:, 3]])
            light = np.einsum("sdnm,snm->sdm", out, waves)
            # Without the turn of the incident light, m = 1 is the constant part. A mirror gives the other polarization.
            mirror = np.zeros_like(light)
            mirror[:, :, 2:] = light[::-1, :, :1:-1]
            a = np.stack([light, mirror], axis=1)  # [scattered + or -, incident + or -, direction, m]
            return weight * np.einsum("asdm,btdm->dabst", a, a.conj())

        x, w = (value.astype(np.float64) for value in gauss(2 * self.order + 2, self.order + 1))
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            products = sum(pool.map(average, np.arccos(x), w)).reshape(-1, 4, 4)
        to, back = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2), np.array([[1, -1j], [1, 1j]]) / math.sqrt(2)
        products = np.kron(to, to.conj()) @ products @ np.kron(back, back.conj())
        return (STOKES @ products @ STOKES.conj().T / 2).real


@functools.lru_cache(maxsize=4)
def orientation_points(pdf, n):
    """The n points and weights of Gauss integration for angles from 0 to 180 degrees that are distributed like pdf."""
    x = (np.arange(4096) + 0.5) / 2048 - 1
    root = np.sqrt([pdf(angle) for angle in 90 * (x + 1)])
    q, _ = np.linalg.qr(root[:, None] * np.polynomial.legendre.legvander(x, n - 1))
    points, vectors = np.linalg.eigh(q.T @ (x[:, None] * q))
    return 90 * (points + 1), (root @ q @ vectors) ** 2


def frame(theta, phi):
    """Unit vectors along a direction, and along growing theta and phi there."""
    cos, sin, x, y = math.cos(theta), math.sin(theta), math.cos(phi), math.sin(phi)
    return np.array([[sin * x, sin * y, cos], [cos * x, cos * y, -sin], [-y, x, 0]])


STOKES = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, -1, -1, 0], [0, -1j, 1j, 0]])


class Scatterer:
    """A spheroid or cylinder and the light that it scatters. The interface is that of pytmatrix.

    Settings are attributes, and also arguments of the constructor. Angles are in degrees.
    """

    RADIUS_EQUAL_VOLUME, RADIUS_EQUAL_AREA, RADIUS_MAXIMUM = 1.0, 0.0, 2.0
    SHAPE_SPHEROID, SHAPE_CYLINDER = -1, -2

    def __init__(self, gpu=None, **settings):
        self.gpu = gpu or crtblas  # without a Device, the default one
        self.radius, self.radius_type = 1.0, self.RADIUS_EQUAL_VOLUME
        self.wavelength, self.m = 1.0, 2.0 + 0j
        self.axis_ratio, self.shape = 1.0, self.SHAPE_SPHEROID  # width / height
        self.ddelt, self.ndgs = 1e-3, 2  # wanted accuracy, integration points for each order
        self.alpha = self.beta = 0.0  # orientation of the axis
        self.thet0, self.thet, self.phi0, self.phi = 90.0, 90.0, 0.0, 180.0  # directions of the light
        self.orient, self.or_pdf, self.n_alpha, self.n_beta = Scatterer.get_SZ_single, None, 5, 10
        self.psd_integrator = self.psd = None
        self.Kw_sqr = 0.93
        self.beta_p = self.beta_w = None  # points and weights for or_pdf
        self._particle = self._tmatrix = None
        self._complete = True
        for name, value in settings.items():
            if not hasattr(self, name):
                raise TypeError(f"unknown setting {name!r}")
            setattr(self, name, value)

    def __setattr__(self, name, value):
        if hasattr(self, "_complete") and not hasattr(self, name):  # such as eps, the old name of axis_ratio
            raise AttributeError(f"unknown setting {name!r}")
        super().__setattr__(name, value)

    def set_geometry(self, geometry):
        self.thet0, self.thet, self.phi0, self.phi, self.alpha, self.beta = geometry

    def get_geometry(self):
        return self.thet0, self.thet, self.phi0, self.phi, self.alpha, self.beta

    @property
    def orient(self):
        """The function that computes S and Z, for example an average over orientations from pytmatrix."""
        return self._orient

    @orient.setter
    def orient(self, function):  # a new function, because rustmatrix uses its own FP64 T-matrix if it finds its own one
        self._orient = lambda particle: function(particle)

    @property
    def tmatrix(self):
        """The TMatrix of the particle, computed again only if the particle has changed."""
        size = self.radius, self.radius_type, self.wavelength
        particle = *size, self.m, self.axis_ratio, self.shape, self.ddelt, self.ndgs
        if self._particle != particle:
            index = complex(self.m)
            if index == 1 or index.imag < 0:
                raise ValueError("m must not be 1, and its imaginary part must be positive for absorption")
            a, c = self._half_axes()
            edges = self.shape == self.SHAPE_CYLINDER
            largest = math.hypot(a, c) if edges else max(a, c)
            a, c = np.array([a, c]).astype(quad)
            surface = functools.partial(cylinder if edges else spheroid, a=a, c=c)
            self._tmatrix = TMatrix(self.gpu, surface, largest, index, self.ddelt, self.ndgs, edges)
            self._particle = particle
        return self._tmatrix

    def _half_axes(self):
        """Half of the width and height, in units of wavelength / 2 pi."""
        a, c = float(self.axis_ratio), 1.0
        if self.shape == self.SHAPE_SPHEROID:
            e = math.sqrt(1 - (min(a, c) / max(a, c)) ** 2)
            curved = a * c if e == 0 else c * c * math.atanh(e) / e if a > c else a * c * math.asin(e) / e
            volume, surface = a * a * c, (a * a + curved) / 2  # of a sphere: radius^3 and radius^2
        elif self.shape == self.SHAPE_CYLINDER:
            volume, surface = 1.5 * a * a * c, a * a / 2 + a * c
        else:
            raise ValueError("shape must be SHAPE_SPHEROID or SHAPE_CYLINDER")
        radii = {1.0: volume ** (1 / 3), 0.0: math.sqrt(surface), 2.0: max(a, c)}
        if self.radius_type not in radii:
            raise ValueError("radius_type must be RADIUS_EQUAL_VOLUME, RADIUS_EQUAL_AREA or RADIUS_MAXIMUM")
        radius = radii[self.radius_type]
        unit = 2 * math.pi * self.radius / (self.wavelength * radius)
        return a * unit, c * unit

    def _light(self, theta, phi, alpha, beta):
        """Angles of a direction in the frame of the particle, and the rotation of theta and phi between the frames."""
        axes = frame(math.radians(beta), math.radians(alpha))[[1, 2, 0]]
        light = frame(math.radians(theta), math.radians(phi)) @ axes.T
        x, y, z = light[0]
        angles = math.atan2(math.hypot(x, y), z), math.atan2(y, x)
        return angles, frame(*angles)[1:] @ light[1:].T

    def get_SZ_single(self, alpha=None, beta=None):
        """Amplitude matrix S and phase matrix Z for one orientation."""
        orientation = self.alpha if alpha is None else alpha, self.beta if beta is None else beta
        incident, turn = self._light(self.thet0, self.phi0, *orientation)
        scattered, turn_back = self._light(self.thet, self.phi, *orientation)
        s = turn_back.T @ self.tmatrix.amplitude(incident, scattered) @ turn * self.wavelength / (2 * math.pi)
        return s, (STOKES @ np.kron(s, s.conj()) @ STOKES.conj().T / 2).real

    def get_SZ_orient(self):
        """S and Z for one orientation or an average, without a size distribution."""
        if self.or_pdf is not None:
            self.beta_p, self.beta_w = orientation_points(self.or_pdf, self.n_beta)
        return self.orient(self)

    def get_SZ(self):
        """S and Z for the current settings."""
        if self.psd_integrator is not None:
            return self.psd_integrator(self.psd, self.get_geometry())
        return self.get_SZ_orient()

    def get_S(self):
        return self.get_SZ()[0]

    def get_Z(self):
        return self.get_SZ()[1]

    def cross_sections(self, h_pol=True):
        """Extinction and scattering for the current orientation, for horizontally or vertically polarized light."""
        incident, turn = self._light(self.thet0, self.phi0, self.alpha, self.beta)
        unit, light = self.wavelength / (2 * math.pi), turn[:, int(h_pol)]
        extinction = 4 * math.pi * (light @ self.tmatrix.amplitude(incident, incident) @ light).imag
        return extinction * unit**2, light**2 @ self.tmatrix.scattered(incident[0]) * unit**2

    def random_cross_sections(self):
        """Extinction and scattering, averaged over all orientations."""
        extinction, scattering = self.tmatrix.light(self.tmatrix.parts) * (self.wavelength / (2 * math.pi)) ** 2
        return float(extinction), float(scattering)

    def random_phase_matrices(self, angles):
        """The phase matrix for each scattering angle in degrees, averaged over all orientations: [angle, 4, 4]."""
        return self.tmatrix.random_phase_matrices(np.radians(angles)) * (self.wavelength / (2 * math.pi)) ** 2


if __name__ == "__main__":
    with crtblas.Device() as gpu:
        print("Device:", gpu.info.name)
        ice = Scatterer(gpu, radius=15.0, wavelength=math.pi, m=1.311, axis_ratio=3)  # FP64 has too few digits for this
        start = time.perf_counter()
        extinction, scattering = ice.random_cross_sections()
        seconds, t = time.perf_counter() - start, ice.tmatrix
        print(f"T-matrix of order {t.order} in {seconds:.2f} s. Its error is about {t.error:.0e}")
        print(f"averages over all orientations: extinction {extinction:.2f}, scattering {scattering:.2f}")
        ice.set_geometry((90.0, 90.0, 0.0, 180.0, 0.0, 0.0))  # light that comes back from the edge of the crystal
        print("amplitude matrix, backwards:", *(np.round(ice.get_S(), 4) + 0).tolist(), sep="\n")
    assert abs(scattering / extinction - 1) < 1e-3  # both are the same, because this ice absorbs no light
