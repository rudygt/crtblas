// Light scattering by a flat ice crystal (a spheroid) with the T-matrix method, for light along its axis.
//
// FP64 and FP128 run the same code: F is the arithmetic, either `double` below or f128.js. Both get the same formulas,
// the same points and the same solver. The formulas are those of Somerville, Auguie and Le Ru, Optics Letters 36, 3482
// (2011), which lose fewer digits than the usual ones. Lengths are in units of wavelength / 2 pi.

import * as quad from "./f128.js";

export { quad };
export const SIZE = 25; // radius of the sphere with the same volume
export const INDEX = 1.311; // ice in visible light, which absorbs nothing
const FIRST_ORDER = 5;

export const double = {
  fromNumber: (x) => x, toNumber: (x) => x, neg: (x) => -x,
  add: (a, b) => a + b, sub: (a, b) => a - b, mul: (a, b) => a * b, div: (a, b) => a / b,
  sqrt: Math.sqrt, cbrt: Math.cbrt, sincos: (x) => [Math.sin(x), Math.cos(x)], ldexp: (x, n) => x * 2 ** n,
  dot: (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0),
};

// The number of waves at which FP128 has settled
export function largestOrder(ratio, size = SIZE) {
  const radius = size * Math.cbrt(ratio);
  return Math.ceil(radius + 6.5 * Math.cbrt(radius));
}

// The first `count` of the n points of Gauss-Legendre integration from 1 down to -1, and their weights
function gauss(F, n, count) {
  const legendre = ({ fromNumber: num, sub, mul, div }, x) => { // the polynomial and its derivative
    let before = num(1), p = x;
    for (let k = 2; k <= n; ++k) [before, p] = [p, div(sub(mul(mul(num(2 * k - 1), x), p), mul(num(k - 1), before)), num(k))];
    return [p, div(mul(num(n), sub(mul(x, p), before)), sub(mul(x, x), num(1)))];
  };
  const newton = (F, x, steps) => {
    for (let i = 0; i < steps; ++i) x = F.sub(x, F.div(...legendre(F, x)));
    return x;
  };
  return Array.from({ length: count }, (_, i) => {
    const x = newton(F, F.fromNumber(newton(double, Math.cos((Math.PI * (i + 0.75)) / (n + 0.5)), 4)), 2);
    const slope = legendre(F, x)[1], one = F.fromNumber(1);
    return [x, F.div(F.fromNumber(2), F.mul(F.mul(F.sub(one, x), F.add(one, x)), F.mul(slope, slope)))];
  });
}

const slopes = ({ fromNumber: num, sub, mul }, f, over, first) =>
  f.map((x, n) => (n ? sub(f[n - 1], mul(mul(num(n), x), over)) : first));

// z j_n(z) and its derivative for n = 0 ... order
function regular(F, order, z) {
  const { fromNumber: num, sub, mul, div, toNumber } = F, over = div(num(1), z), largest = Math.max(order, toNumber(z)), ratios = [];
  let ratio = num(0);
  for (let n = Math.floor(largest + 12 * Math.sqrt(largest) + 30); n > 0; --n) { // downwards, because upwards is unstable
    ratio = div(num(1), sub(mul(num(2 * n + 1), over), ratio));
    if (n <= order) ratios[n] = ratio;
  }
  const [sin, cos] = F.sincos(z);
  // Two formulas for n = 1, because each one loses digits somewhere
  const direct = toNumber(z) >= 1 && Math.abs(toNumber(sin)) < Math.abs(toNumber(cos));
  const f = [sin, direct ? sub(mul(sin, over), cos) : mul(sin, ratios[1])];
  for (let n = 2; n <= order; ++n) f.push(mul(f[n - 1], ratios[n]));
  return [f, slopes(F, f, over, cos)];
}

// x y_n(x) and its derivative
function irregular(F, order, x) {
  const { fromNumber: num, sub, mul, div, neg } = F, over = div(num(1), x), [sin, cos] = F.sincos(x);
  const f = [neg(cos), sub(neg(mul(cos, over)), sin)];
  for (let n = 2; n <= order; ++n) f.push(sub(mul(mul(num(2 * n - 1), over), f[n - 1]), f[n - 2]));
  return [f, slopes(F, f, over, sin)];
}

// The Wigner functions d(n, 0, 1), their derivatives tau, and pi = d / sin
function angular(F, order, cos, sin) {
  const { fromNumber: num, sub, mul, div, sqrt } = F, root = Array.from({ length: order + 2 }, (_, n) => sqrt(num(Math.max(n * n - 1, 0))));
  const d = [num(0), mul(sqrt(num(0.5)), sin)];
  for (let n = 1; n < order; ++n) d.push(div(sub(mul(mul(num(2 * n + 1), cos), d[n]), mul(root[n], d[n - 1])), root[n + 1]));
  const tau = d.map((x, n) => (n ? div(sub(mul(mul(num(n), cos), x), mul(root[n], d[n - 1])), sin) : x));
  return { d, tau, pi: d.map((x) => div(x, sin)) };
}

// Everything that the integrals need, at each point of the upper half of the surface
function surface(F, ratio, order, size) {
  const { fromNumber: num, add, sub, mul, div, sqrt } = F, one = num(1), index = div(num(INDEX * 1000), num(1000));
  const c = div(num(size), F.cbrt(num(ratio * ratio))), a = mul(num(ratio), c); // half of the thickness and of the width
  const bend = sub(div(one, mul(c, c)), div(one, mul(a, a)));
  return gauss(F, 2 * (order + 14), order + 14).map(([cos, weight]) => {
    const sin = sqrt(mul(sub(one, cos), add(one, cos))), u = div(sin, a), v = div(cos, c);
    const r2 = div(one, add(mul(u, u), mul(v, v))), r = sqrt(r2), slope = mul(mul(mul(r2, r), mul(sin, cos)), bend);
    const [f, fs] = regular(F, order, mul(index, r)), [j, js] = regular(F, order, r), [y, ys] = irregular(F, order, r);
    const g = mul(weight, slope); // f: inside the crystal. z: outside, regular and irregular. s: slope
    return { weight, f, fs, z: [j, y], zs: [js, ys], ...angular(F, order, cos, sin), g, gs: div(g, sin), gr: div(g, mul(index, r2)), move: Math.round((order / 2) * Math.log2(F.toNumber(r))) };
  });
}

// The matrices P and U of the linear system, rounded to FP64: [P or U][kind of the row, kind of the column][n][k].
// Only this part needs more than 16 digits, because huge numbers almost cancel in the sums over the points.
export async function integrals(F, ratio, multiply, order = largestOrder(ratio), size = SIZE) {
  const { fromNumber: num, add, sub, mul, div, neg, dot } = F, points = surface(F, ratio, order, size);
  const waves = Array.from({ length: order }, (_, i) => i + 1), a = [0, ...waves].map((n) => num(n * (n + 1)));
  const index = div(num(INDEX * 1000), num(1000)), over = div(num(1), sub(mul(index, index), num(1)));
  // A power of two for each point moves from one factor to the other, so that each row has numbers of similar size
  const table = (sign, terms) => waves.map((n) => terms.flatMap((f) => points.map((p) => F.ldexp(f(p, n), sign * p.move))));
  const rows = (f) => [0, 1].flatMap((q) => table(1, f(q)));
  const columns = (f) => table(-1, f);

  const products = await multiply([
    [rows((q) => [(p, n) => mul(mul(a[n], p.d[n]), p.z[q][n]), (p, n) => mul(p.tau[n], p.z[q][n])]),
      columns([(p, k) => mul(mul(p.g, p.tau[k]), p.f[k]), (p, k) => neg(mul(mul(a[k], mul(p.g, p.d[k])), p.f[k]))])],
    [rows((q) => [(p, n) => mul(p.d[n], p.z[q][n])]), columns([(p, k) => mul(mul(p.gs, p.d[k]), p.fs[k])])],
    [rows((q) => [(p, n) => mul(p.d[n], p.zs[q][n])]), columns([(p, k) => mul(mul(p.gs, p.d[k]), p.f[k])])],
    [rows((q) => [(p, n) => mul(mul(a[n], p.d[n]), p.zs[q][n]), (p, n) => mul(p.tau[n], p.zs[q][n]),
      (p, n) => mul(mul(a[n], p.d[n]), p.z[q][n]), (p, n) => mul(mul(a[n], p.tau[n]), p.z[q][n])]),
      columns([(p, k) => mul(mul(p.g, p.tau[k]), p.fs[k]), (p, k) => neg(mul(mul(a[k], mul(p.g, p.d[k])), p.fs[k])),
        (p, k) => mul(mul(a[k], mul(p.gr, p.tau[k])), p.f[k]), (p, k) => neg(mul(mul(a[k], mul(p.gr, p.d[k])), p.f[k]))])],
  ]);

  const same = (q, n) => { // n = k needs other formulas
    const terms = [[], [], []], factors = [[], []];
    for (const p of points) {
      const u = mul(p.zs[q][n], p.f[n]), v = mul(p.z[q][n], p.fs[n]);
      factors[0].push(mul(p.weight, add(mul(p.pi[n], p.pi[n]), mul(p.tau[n], p.tau[n]))));
      factors[1].push(mul(mul(p.d[n], p.tau[n]), mul(p.gr, a[n])));
      terms[0].push(mul(over, sub(mul(index, v), u)));
      terms[1].push(mul(over, sub(mul(index, u), v)));
      terms[2].push(mul(p.z[q][n], p.f[n]));
    }
    return [dot(factors[0], terms[0]), add(dot(factors[0], terms[1]), dot(factors[1], terms[2]))];
  };
  return [0, 1].map((q) => {
    const [m11, m12, m21, m22] = products.map((m) => (n, k) => m[q * order + n - 1][k - 1]), parts = { 11: [], 12: [], 21: [], 22: [] };
    for (const n of waves) {
      const diagonal = same(q, n);
      for (const name in parts) parts[name][n] = [];
      for (const k of waves) {
        if ((n + k) % 2) {
          parts[12][n][k] = F.toNumber(m12(n, k));
          parts[21][n][k] = -F.toNumber(m21(n, k));
        } else {
          const gap = sub(a[n], a[k]);
          parts[11][n][k] = F.toNumber(n === k ? diagonal[0] : div(m11(n, k), gap));
          parts[22][n][k] = F.toNumber(n === k ? diagonal[1] : div(m22(n, k), neg(gap)));
        }
      }
    }
    return parts;
  });
}

// Matrix products on the CPU. Rows and columns are lists, and half of the results are not needed.
export const onCpu = (F) => (jobs) => jobs.map(([rows, columns], job) => rows.map((row, i) =>
  columns.map((column, k) => ((i % columns.length + k) % 2 === (job === 1 || job === 2 ? 1 : 0) ? F.dot(row, column) : F.fromNumber(0)))));

// Solves the complex system (P + i U) x = w in FP64. Powers of two make the rows and columns similar in size.
function solve(P, U, w) {
  const n = w.length, re = P.map((row) => Float64Array.from(row)), im = U.map((row) => Float64Array.from(row));
  const power = (values) => 2 ** -Math.round(Math.log2(values.reduce((m, x) => Math.max(m, Math.abs(x)), 0)));
  const rows = re.map((row, i) => power([...row, ...im[i]]));
  const columns = w.map((_, k) => power(re.flatMap((row, i) => [row[k] * rows[i], im[i][k] * rows[i]])));
  const x = w.map((value, i) => value * rows[i]), y = w.map(() => 0);
  for (let i = 0; i < n; ++i) for (let k = 0; k < n; ++k) { re[i][k] *= rows[i] * columns[k]; im[i][k] *= rows[i] * columns[k]; }
  for (let k = 0; k < n; ++k) {
    let best = k;
    for (let i = k; i < n; ++i) if (Math.hypot(re[i][k], im[i][k]) > Math.hypot(re[best][k], im[best][k])) best = i;
    for (const list of [re, im, x, y]) [list[k], list[best]] = [list[best], list[k]];
    const a = re[k][k], b = im[k][k], size = a * a + b * b;
    for (let i = k + 1; i < n; ++i) {
      const fr = (re[i][k] * a + im[i][k] * b) / size, fi = (im[i][k] * a - re[i][k] * b) / size;
      for (let j = k + 1; j < n; ++j) {
        re[i][j] -= fr * re[k][j] - fi * im[k][j];
        im[i][j] -= fr * im[k][j] + fi * re[k][j];
      }
      x[i] -= fr * x[k] - fi * y[k];
      y[i] -= fr * y[k] + fi * x[k];
    }
  }
  for (let i = n - 1; i >= 0; --i) {
    for (let k = i + 1; k < n; ++k) {
      x[i] -= re[i][k] * x[k] - im[i][k] * y[k];
      y[i] -= re[i][k] * y[k] + im[i][k] * x[k];
    }
    const a = re[i][i], b = im[i][i], size = a * a + b * b;
    [x[i], y[i]] = [(x[i] * a + y[i] * b) / size, (y[i] * a - x[i] * b) / size];
  }
  return [x.map((value, k) => value * columns[k]), y.map((value, k) => value * columns[k])];
}

// One try: the answer with the waves up to an order. `extinction` is the light that the crystal takes out of the beam,
// and `scattering` the light that comes out again. Without absorption, they must be equal.
export function answer([P, U], order) {
  let extinction = 0, scattering = 0;
  const waves = [];
  for (const parity of [0, 1]) { // two systems, because the crystal has a mirror plane
    const list = [];
    for (const kind of [1, 2]) for (let n = 1; n <= order; ++n) if ((n + kind + parity) % 2 === 0) list.push([kind, n]);
    const matrix = (m) => list.map(([row, n]) => list.map(([column, k]) => m[`${row}${column}`][n][k])), p = matrix(P);
    // The incoming light is this times i^parity
    const light = list.map(([kind, n]) => Math.sqrt(n * (n + 1)) * ((n - (kind === 1 ? 1 : 0) - parity) % 4 === 0 ? 1 : -1));
    const [x, y] = solve(p, matrix(U), light);
    list.forEach(([kind, n], i) => {
      const re = -double.dot(p[i], x), im = -double.dot(p[i], y), unit = (2 * n + 1) / (n * (n + 1));
      extinction -= 2 * Math.PI * unit * re * light[i];
      scattering += 2 * Math.PI * unit * (re * re + im * im);
      waves.push({ kind, n, re, im, turn: parity + (kind === 1 ? 1 : 0) - n }); // times i^turn
    });
  }
  return { order, extinction, scattering, waves };
}

// The answers for all orders
export function tries(system, last) {
  return Array.from({ length: last - FIRST_ORDER + 1 }, (_, i) => answer(system, FIRST_ORDER + i));
}

export const difference = (a, b) =>
  Math.max(Math.abs(a.extinction / b.extinction - 1), Math.abs(a.scattering / b.scattering - 1));

// Has an answer settled? NASA's program and pytmatrix stop in the same way: when one more wave changes little.
export const settles = (list, limit = 1e-3) => list.some((x, i) => i > 0 && difference(x, list[i - 1]) < limit);

// Brightness in the directions 0 ... 180 degrees. Its sum over all directions is `scattering`.
export function pattern({ order, waves }) {
  return Array.from({ length: 181 }, (_, degree) => {
    const angle = Math.min(Math.max((degree * Math.PI) / 180, 1e-6), Math.PI - 1e-6); // sin must not be 0
    const { pi, tau } = angular(double, order, Math.cos(angle), Math.sin(angle)), sums = [0, 0, 0, 0];
    for (const { kind, n, re, im, turn } of waves) {
      const unit = (2 * n + 1) / (n * (n + 1)), quarter = (((turn % 4) + 4) % 4);
      const [a, b] = [[re, im], [-im, re], [-re, -im], [im, -re]][quarter], [u, v] = kind === 1 ? [pi[n], tau[n]] : [tau[n], pi[n]];
      sums[0] += unit * a * u; sums[1] += unit * b * u; sums[2] += unit * a * v; sums[3] += unit * b * v;
    }
    return double.dot(sums, sums) / 2;
  });
}
