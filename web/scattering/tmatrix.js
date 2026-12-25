// Axisymmetric Waterman EBCM / T-matrix solver for face-on oblate ice spheroids (m = 1.311).
//
// Computes m = 1 (exact for face-on incidence along the symmetry axis) in both:
//   - FP64 (standard IEEE-754 double, blows up as the crystal flattens or grows)
//   - FP128 (128-bit mantissa arbitrary-exponent CPU setup + WebGPU QGEMM via crtblas-webgpu.js)
//
// For non-absorbing ice (real refractive index m_r = 1.311), energy conservation demands:
//   C_sca == C_ext
// which gives an immediate, exact, independent check of both FP64 and FP128!

import * as F from "./f128.js";

const MR_F64 = 1.311;
const MR_F128 = F.div(F.fromInt(1311), F.fromInt(1000));

// Auto-choose truncation order N and quadrature points N_g for a given (size, eps).
export function chooseParams(size, eps) {
  const a = size * Math.cbrt(eps); // equatorial semi-axis (largest dimension in units of lambda/2pi)
  const nmax = Math.max(12, Math.min(64, Math.ceil(a + 4.2 * Math.cbrt(a) + 6 + (eps > 3.5 ? 2 * (eps - 3) : 0))));
  const ng = Math.max(64, Math.min(190, Math.ceil(2.6 * nmax + 18)));
  return { nmax, ng };
}

// Oblate spheroid cross-section contour (x, z) normalized for canvas drawing.
export function spheroidContour(size, eps, samples = 128) {
  const c = size / Math.cbrt(eps * eps);
  const a = eps * c;
  const pts = [];
  for (let i = 0; i <= samples; ++i) {
    const th = (2 * Math.PI * i) / samples;
    pts.push([a * Math.sin(th), c * Math.cos(th)]);
  }
  return { a, c, pts };
}

// ---------------- FP64 solver ----------------

function gaussLegendre64(n) {
  const x = new Float64Array(n), w = new Float64Array(n);
  const m = (n + 1) >> 1;
  for (let i = 0; i < m; ++i) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let pp = 0;
    for (let it = 0; it < 40; ++it) {
      let p1 = 1, p2 = 0;
      for (let j = 1; j <= n; ++j) {
        const p3 = p2; p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = (n * (z * p1 - p2)) / (z * z - 1);
      const z1 = z;
      z = z1 - p1 / pp;
      if (Math.abs(z - z1) < 1e-15) break;
    }
    x[i] = -z; x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
  }
  return { x, w };
}

function sphBessel64(nmax, z, j, y) {
  const cz = Math.cos(z), sz = Math.sin(z);
  y[0] = -cz / z;
  if (nmax >= 1) y[1] = -cz / (z * z) - sz / z;
  for (let n = 1; n < nmax; ++n) y[n + 1] = ((2 * n + 1) / z) * y[n] - y[n - 1];
  const nstart = nmax + Math.max(40, Math.floor(z * 1.5) + 25);
  const tmp = new Float64Array(nstart + 2);
  tmp[nstart] = 1;
  for (let n = nstart; n >= 1; --n) {
    tmp[n - 1] = ((2 * n + 1) / z) * tmp[n] - tmp[n + 1];
    if (Math.abs(tmp[n - 1]) > 1e100) {
      for (let k = n - 1; k <= nstart; ++k) tmp[k] *= 1e-100;
    }
  }
  const scale = sz / z / tmp[0];
  for (let n = 0; n <= nmax; ++n) j[n] = tmp[n] * scale;
}

function wignerM1_64(nmax, ct, st, d, pi, tau) {
  const dm = Math.SQRT1_2 * st;
  d[1] = dm;
  if (nmax >= 2) d[2] = Math.sqrt(3) * ct * dm;
  for (let n = 2; n < nmax; ++n) {
    d[n + 1] = ((2 * n + 1) * ct * d[n] - Math.sqrt(n * n - 1) * d[n - 1]) / Math.sqrt((n + 1) * (n + 1) - 1);
  }
  for (let n = 1; n <= nmax; ++n) {
    pi[n] = d[n] / st;
    const prev = n > 1 ? d[n - 1] : 0;
    tau[n] = (n * ct * d[n] - Math.sqrt(n * n - 1) * prev) / st;
  }
}

function solveComplexLU64(dim, Are, Aim, bre, bim) {
  // In-place LU with partial pivoting on complex (Are + i Aim) * x = (bre + i bim)
  const A_re = Are.slice(), A_im = Aim.slice();
  const b_re = bre.slice(), b_im = bim.slice();
  let minPiv = Infinity, maxPiv = 0;
  for (let k = 0; k < dim; ++k) {
    let piv = k, mx = A_re[k * dim + k] ** 2 + A_im[k * dim + k] ** 2;
    for (let i = k + 1; i < dim; ++i) {
      const v = A_re[i * dim + k] ** 2 + A_im[i * dim + k] ** 2;
      if (v > mx) { mx = v; piv = i; }
    }
    if (!(mx > 0) || !Number.isFinite(mx)) return { ok: false, xre: null, xim: null, condEst: Infinity };
    const pm = Math.sqrt(mx);
    if (pm < minPiv) minPiv = pm;
    if (pm > maxPiv) maxPiv = pm;
    if (piv !== k) {
      for (let j = k; j < dim; ++j) {
        const a = k * dim + j, b = piv * dim + j;
        let t = A_re[a]; A_re[a] = A_re[b]; A_re[b] = t;
        t = A_im[a]; A_im[a] = A_im[b]; A_im[b] = t;
      }
      let t = b_re[k]; b_re[k] = b_re[piv]; b_re[piv] = t;
      t = b_im[k]; b_im[k] = b_im[piv]; b_im[piv] = t;
    }
    const pr = A_re[k * dim + k], pi = A_im[k * dim + k], pd = pr * pr + pi * pi;
    const ir = pr / pd, ii = -pi / pd;
    for (let i = k + 1; i < dim; ++i) {
      const ar = A_re[i * dim + k], ai = A_im[i * dim + k];
      const fr = ar * ir - ai * ii, fi = ar * ii + ai * ir;
      A_re[i * dim + k] = 0; A_im[i * dim + k] = 0;
      for (let j = k + 1; j < dim; ++j) {
        const br = A_re[k * dim + j], bi = A_im[k * dim + j];
        A_re[i * dim + j] -= fr * br - fi * bi;
        A_im[i * dim + j] -= fr * bi + fi * br;
      }
      const br = b_re[k], bi = b_im[k];
      b_re[i] -= fr * br - fi * bi;
      b_im[i] -= fr * bi + fi * br;
    }
  }
  const xre = new Float64Array(dim), xim = new Float64Array(dim);
  for (let i = dim - 1; i >= 0; --i) {
    let sr = b_re[i], si = b_im[i];
    for (let k = i + 1; k < dim; ++k) {
      const ar = A_re[i * dim + k], ai = A_im[i * dim + k];
      sr -= ar * xre[k] - ai * xim[k];
      si -= ar * xim[k] + ai * xre[k];
    }
    const pr = A_re[i * dim + i], pi = A_im[i * dim + i], pd = pr * pr + pi * pi;
    xre[i] = (sr * pr + si * pi) / pd;
    xim[i] = (si * pr - sr * pi) / pd;
  }
  return { ok: true, xre, xim, condEst: maxPiv / minPiv };
}

function solveFactorLU64(dim, Are, Aim) {
  // Complex LU factorization with partial pivoting, reusable for iterative refinement.
  const luR = Are.slice(), luI = Aim.slice();
  const ipiv = new Int32Array(dim);
  let minPiv = Infinity, maxPiv = 0;
  for (let k = 0; k < dim; ++k) {
    let piv = k, mx = luR[k * dim + k] ** 2 + luI[k * dim + k] ** 2;
    for (let i = k + 1; i < dim; ++i) {
      const v = luR[i * dim + k] ** 2 + luI[i * dim + k] ** 2;
      if (v > mx) { mx = v; piv = i; }
    }
    if (!(mx > 0) || !Number.isFinite(mx)) return null;
    const pm = Math.sqrt(mx);
    if (pm < minPiv) minPiv = pm;
    if (pm > maxPiv) maxPiv = pm;
    ipiv[k] = piv;
    if (piv !== k) {
      for (let j = 0; j < dim; ++j) {
        const a = k * dim + j, b = piv * dim + j;
        let t = luR[a]; luR[a] = luR[b]; luR[b] = t;
        t = luI[a]; luI[a] = luI[b]; luI[b] = t;
      }
    }
    const pr = luR[k * dim + k], pi = luI[k * dim + k], pd = pr * pr + pi * pi;
    const ir = pr / pd, ii = -pi / pd;
    for (let i = k + 1; i < dim; ++i) {
      const ar = luR[i * dim + k], ai = luI[i * dim + k];
      const fr = ar * ir - ai * ii, fi = ar * ii + ai * ir;
      luR[i * dim + k] = fr; luI[i * dim + k] = fi;
      for (let j = k + 1; j < dim; ++j) {
        const br = luR[k * dim + j], bi = luI[k * dim + j];
        luR[i * dim + j] -= fr * br - fi * bi;
        luI[i * dim + j] -= fr * bi + fi * br;
      }
    }
  }
  return {
    condEst: maxPiv / minPiv,
    solve(bre, bim) {
      const xre = bre.slice(), xim = bim.slice();
      for (let k = 0; k < dim; ++k) {
        const p = ipiv[k];
        if (p !== k) {
          let t = xre[k]; xre[k] = xre[p]; xre[p] = t;
          t = xim[k]; xim[k] = xim[p]; xim[p] = t;
        }
      }
      for (let i = 1; i < dim; ++i) {
        let sr = xre[i], si = xim[i];
        for (let k = 0; k < i; ++k) {
          const lr = luR[i * dim + k], li = luI[i * dim + k];
          sr -= lr * xre[k] - li * xim[k];
          si -= lr * xim[k] + li * xre[k];
        }
        xre[i] = sr; xim[i] = si;
      }
      for (let i = dim - 1; i >= 0; --i) {
        let sr = xre[i], si = xim[i];
        for (let k = i + 1; k < dim; ++k) {
          const ur = luR[i * dim + k], ui = luI[i * dim + k];
          sr -= ur * xre[k] - ui * xim[k];
          si -= ur * xim[k] + ui * xre[k];
        }
        const pr = luR[i * dim + i], pi = luI[i * dim + i], pd = pr * pr + pi * pi;
        xre[i] = (sr * pr + si * pi) / pd;
        xim[i] = (si * pr - sr * pi) / pd;
      }
      return { xre, xim };
    },
  };
}

function angularIntensity64(nmax, vscaR, vscaI, angles = 181) {
  // Compute unpolarized differential scattering intensity I(theta) = 0.5*(|S11|^2 + |S22|^2)
  // normalized so integral_0^pi I(theta) * 2*pi*sin(theta) dtheta == C_sca.
  const out = new Float64Array(angles);
  const d = new Float64Array(nmax + 1), pi = new Float64Array(nmax + 1), tau = new Float64Array(nmax + 1);
  for (let a = 0; a < angles; ++a) {
    const th = (Math.PI * a) / (angles - 1);
    const st = Math.sin(th), ct = Math.cos(th);
    if (th === 0 || a === angles - 1) {
      // Exact analytic limit at 0 and pi: pi_1n = tau_1n = 0.5 * sqrt(n(n+1)/2) -> S11(0) normalization matches C_sca
      const sgn = a === 0 ? 1 : -1;
      for (let n = 1; n <= nmax; ++n) {
        const val = Math.sqrt((n * (n + 1)) / 8);
        pi[n] = a === 0 ? val : (n & 1 ? val : -val);
        tau[n] = a === 0 ? val : sgn * (n & 1 ? val : -val);
      }
    } else {
      wignerM1_64(nmax, ct, st, d, pi, tau);
    }
    let s11r = 0, s11i = 0, s22r = 0, s22i = 0;
    for (let i = 0; i < nmax; ++i) {
      const n = i + 1;
      // (-i)^n * sqrt((2n+1)/(n(n+1))) * [a_n pi_n + b_n tau_n] -> normalized so integral I dOmega == C_sca
      const amp = Math.sqrt((2 * n + 1) / (n * (n + 1)));
      const ar = vscaR[i], ai = vscaI[i], br = vscaR[nmax + i], bi = vscaI[nmax + i];
      const rmod = n & 3;
      const pr = rmod === 0 ? amp : rmod === 2 ? -amp : 0;
      const pim = rmod === 1 ? -amp : rmod === 3 ? amp : 0;
      const f1r = ar * pi[n] + br * tau[n], f1i = ai * pi[n] + bi * tau[n];
      const f2r = ar * tau[n] + br * pi[n], f2i = ai * tau[n] + bi * pi[n];
      s11r += pr * f1r - pim * f1i;
      s11i += pr * f1i + pim * f1r;
      s22r += pr * f2r - pim * f2i;
      s22i += pr * f2i + pim * f2r;
    }
    out[a] = 0.5 * (s11r * s11r + s11i * s11i + s22r * s22r + s22i * s22i);
  }
  return out;
}

export function solveTmatrix64(size, eps, nmax, ng) {
  const t0 = performance.now();
  const c = size / Math.cbrt(eps * eps), a = eps * c;
  const invA2 = 1 / (a * a), invC2 = 1 / (c * c);
  const { x: gx, w: gw } = gaussLegendre64(ng);
  const M = nmax, dim = 2 * M;
  const rJ11 = new Float64Array(M * M), rJ12 = new Float64Array(M * M), rJ21 = new Float64Array(M * M), rJ22 = new Float64Array(M * M);
  const yJ11 = new Float64Array(M * M), yJ12 = new Float64Array(M * M), yJ21 = new Float64Array(M * M), yJ22 = new Float64Array(M * M);
  const jx = new Float64Array(nmax + 1), yx = new Float64Array(nmax + 1), jy = new Float64Array(nmax + 1), yy = new Float64Array(nmax + 1);
  const djx = new Float64Array(nmax + 1), dyx = new Float64Array(nmax + 1), djy = new Float64Array(nmax + 1);
  const d = new Float64Array(nmax + 1), pi = new Float64Array(nmax + 1), tau = new Float64Array(nmax + 1);

  for (let g = 0; g < ng; ++g) {
    const ct = gx[g], wt = gw[g], st = Math.sqrt(1 - ct * ct);
    const r = 1 / Math.sqrt(st * st * invA2 + ct * ct * invC2);
    const dr = -r * r * r * st * ct * (invA2 - invC2);
    const x = r, y = MR_F64 * r, r2 = r * r;
    sphBessel64(nmax, x, jx, yx);
    sphBessel64(nmax, y, jy, yy);
    wignerM1_64(nmax, ct, st, d, pi, tau);
    for (let n = 1; n <= nmax; ++n) {
      djx[n] = jx[n - 1] - (n / x) * jx[n];
      dyx[n] = yx[n - 1] - (n / x) * yx[n];
      djy[n] = jy[n - 1] - (n / y) * jy[n];
    }
    for (let i = 0; i < M; ++i) {
      const n = i + 1, nn = n * (n + 1), dn = d[n], pn = pi[n], tn = tau[n];
      const jxn = jx[n], yxn = yx[n], djxn = djx[n], dyxn = dyx[n];
      for (let j = 0; j < M; ++j) {
        const np = j + 1, nnp = np * (np + 1), dnp = d[np], pnp = pi[np], tnp = tau[np];
        const jyn = jy[np], djyn = djy[np];
        const g1 = pn * pnp + tn * tnp, g2 = pn * tnp + tn * pnp;
        const c11 = r2 * jyn * g2;
        const c12a = r2 * jyn * g1, c12b = dr * nn * jyn * dn * tnp;
        const c21 = r2 * djyn * g1 + (dr / MR_F64) * nnp * jyn * dnp * tn;
        const c22a = r2 * djyn * g2 + (dr / MR_F64) * nnp * jyn * dnp * pn;
        const c22b = dr * nn * djyn * dn * pnp;
        const idx = i * M + j;
        rJ11[idx] += wt * (c11 * jxn);
        rJ12[idx] += wt * (c12a * djxn + c12b * jxn);
        rJ21[idx] += wt * (c21 * jxn);
        rJ22[idx] += wt * (c22a * djxn + c22b * jxn);
        yJ11[idx] += wt * (c11 * yxn);
        yJ12[idx] += wt * (c12a * dyxn + c12b * yxn);
        yJ21[idx] += wt * (c21 * yxn);
        yJ22[idx] += wt * (c22a * dyxn + c22b * yxn);
      }
    }
  }

  // Build Q^T (for T*Q = P => Q^T * u = v_inc, then v_sca = P^T * u)
  const QtR = new Float64Array(dim * dim), QtI = new Float64Array(dim * dim);
  const PtR = new Float64Array(dim * dim), PtI = new Float64Array(dim * dim);
  for (let i = 0; i < M; ++i) {
    const n = i + 1;
    for (let j = 0; j < M; ++j) {
      const np = j + 1;
      const fac = 0.5 * Math.sqrt(((2 * n + 1) * (2 * np + 1)) / (n * (n + 1) * np * (np + 1)));
      const ij = i * M + j;
      const re11 = rJ12[ij] - MR_F64 * rJ21[ij], im11 = yJ12[ij] - MR_F64 * yJ21[ij];
      const re22 = MR_F64 * rJ12[ij] - rJ21[ij], im22 = MR_F64 * yJ12[ij] - yJ21[ij];
      const re12 = MR_F64 * rJ11[ij] + rJ22[ij], im12 = MR_F64 * yJ11[ij] + yJ22[ij];
      const re21 = rJ11[ij] + MR_F64 * rJ22[ij], im21 = yJ11[ij] + MR_F64 * yJ22[ij];
      // Transpose: place (i,j) at (j,i)
      const k11 = j * dim + i, k12 = (M + j) * dim + i, k21 = j * dim + (M + i), k22 = (M + j) * dim + (M + i);
      // q11 = -i * fac * (re + i im) = fac * (im - i re)
      QtR[k11] = fac * im11; QtI[k11] = -fac * re11;
      QtR[k22] = fac * im22; QtI[k22] = -fac * re22;
      // q12 = -fac * (re + i im)
      QtR[k12] = -fac * re12; QtI[k12] = -fac * im12;
      QtR[k21] = -fac * re21; QtI[k21] = -fac * im21;
      // P = -RgQ (only rJ): p11 = +i * fac * re11, p12 = +fac * re12
      PtR[k11] = 0; PtI[k11] = fac * re11;
      PtR[k22] = 0; PtI[k22] = fac * re22;
      PtR[k12] = fac * re12; PtI[k12] = 0;
      PtR[k21] = fac * re21; PtI[k21] = 0;
    }
  }

  // Face-on incident vector: p_n = q_n = sqrt(2n+1) * i^n
  const vR = new Float64Array(dim), vI = new Float64Array(dim);
  for (let i = 0; i < M; ++i) {
    const n = i + 1, amp = Math.sqrt(2 * n + 1), rmod = n & 3;
    const pr = rmod === 0 ? amp : rmod === 2 ? -amp : 0;
    const pim = rmod === 1 ? amp : rmod === 3 ? -amp : 0;
    vR[i] = pr; vI[i] = pim; vR[M + i] = pr; vI[M + i] = pim;
  }

  // Solve Q^T * u = v_inc (Wait: T = P * Q^-1 => T * v_inc = P * (Q^-1 * v_inc)!)
  // NOTE: solve Q * u = v_inc directly (not Q^T!). So un-transpose: Q[i,j] = Qt[j,i], P[i,j] = Pt[j,i].
  const QR = new Float64Array(dim * dim), QI = new Float64Array(dim * dim);
  const PR = new Float64Array(dim * dim), PI_m = new Float64Array(dim * dim);
  for (let i = 0; i < dim; ++i) {
    for (let j = 0; j < dim; ++j) {
      QR[i * dim + j] = QtR[j * dim + i];
      QI[i * dim + j] = QtI[j * dim + i];
      PR[i * dim + j] = PtR[j * dim + i];
      PI_m[i * dim + j] = PtI[j * dim + i];
    }
  }
  const sol = solveComplexLU64(dim, QR, QI, vR, vI);
  if (!sol.ok) {
    return { csca: NaN, cext: NaN, relErr: Infinity, condEst: Infinity, intensity: new Float64Array(181), ms: performance.now() - t0 };
  }
  const sR = new Float64Array(dim), sI = new Float64Array(dim);
  for (let i = 0; i < dim; ++i) {
    let rr = 0, ri = 0;
    for (let j = 0; j < dim; ++j) {
      const pr = PR[i * dim + j], pi_ = PI_m[i * dim + j], ur = sol.xre[j], ui = sol.xim[j];
      rr += pr * ur - pi_ * ui;
      ri += pr * ui + pi_ * ur;
    }
    sR[i] = rr; sI[i] = ri;
  }
  let csca = 0, cext = 0;
  for (let i = 0; i < dim; ++i) {
    csca += sR[i] * sR[i] + sI[i] * sI[i];
    cext -= sR[i] * vR[i] + sI[i] * vI[i];
  }
  csca *= 2 * Math.PI;
  cext *= 2 * Math.PI;
  const relErr = Math.abs(cext - csca) / Math.max(Math.abs(cext), 1e-30);
  const intensity = angularIntensity64(nmax, sR, sI, 181);
  return { csca, cext, relErr, condEst: sol.condEst, intensity, ms: performance.now() - t0 };
}

// ---------------- FP128 solver (CPU f128 setup + optional WebGPU QGEMM) ----------------

const _gl128Cache = new Map();
function gaussLegendre128(n) {
  if (_gl128Cache.has(n)) return _gl128Cache.get(n);
  const x = new Array(n), w = new Array(n);
  const m = (n + 1) >> 1;
  const nF = F.fromInt(n), nHalf = F.add(nF, F.HALF);
  for (let i = 0; i < m; ++i) {
    let z = F.cos(F.div(F.mul(F.PI, F.fromNumber(i + 0.75)), nHalf));
    let pp = F.ZERO;
    for (let it = 0; it < 20; ++it) {
      let p1 = F.ONE, p2 = F.ZERO;
      for (let j = 1; j <= n; ++j) {
        const p3 = p2; p2 = p1;
        p1 = F.div(F.sub(F.mul(F.mulInt(z, 2 * j - 1), p2), F.mulInt(p3, j - 1)), F.fromInt(j));
      }
      pp = F.div(F.mulInt(F.sub(F.mul(z, p1), p2), n), F.sub(F.mul(z, z), F.ONE));
      const dz = F.div(p1, pp);
      z = F.sub(z, dz);
      if (dz.m === 0n || F.exponent(dz) < -120) break;
    }
    x[i] = F.neg(z);
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = F.div(F.TWO, F.mul(F.sub(F.ONE, F.mul(z, z)), F.mul(pp, pp)));
  }
  const res = { x, w };
  _gl128Cache.set(n, res);
  return res;
}

function sphBessel128(nmax, z) {
  const j = new Array(nmax + 1), y = new Array(nmax + 1);
  const [sz, cz] = F.sincos(z);
  const invZ = F.div(F.ONE, z);
  y[0] = F.mul(F.neg(cz), invZ);
  if (nmax >= 1) y[1] = F.sub(F.mul(y[0], invZ), F.mul(sz, invZ));
  for (let n = 1; n < nmax; ++n) {
    y[n + 1] = F.sub(F.mul(F.mulInt(invZ, 2 * n + 1), y[n]), y[n - 1]);
  }
  const nstart = nmax + Math.max(55, Math.floor(F.toNumber(z) * 1.5) + 35);
  const tmp = new Array(nstart + 2).fill(F.ZERO);
  tmp[nstart] = F.ONE;
  for (let n = nstart; n >= 1; --n) {
    tmp[n - 1] = F.sub(F.mul(F.mulInt(invZ, 2 * n + 1), tmp[n]), tmp[n + 1]);
  }
  const scale = F.div(F.mul(sz, invZ), tmp[0]);
  for (let n = 0; n <= nmax; ++n) j[n] = F.mul(tmp[n], scale);
  return { j, y };
}

function wignerM1_128(nmax, ct, st) {
  const d = new Array(nmax + 1).fill(F.ZERO);
  const pi = new Array(nmax + 1).fill(F.ZERO);
  const tau = new Array(nmax + 1).fill(F.ZERO);
  const dm = F.mul(F.sqrt(F.HALF), st);
  d[1] = dm;
  if (nmax >= 2) d[2] = F.mul(F.mul(F.sqrt(F.fromInt(3)), ct), dm);
  for (let n = 2; n < nmax; ++n) {
    const a = F.sqrt(F.fromInt((n + 1) * (n + 1) - 1));
    const b = F.sqrt(F.fromInt(n * n - 1));
    d[n + 1] = F.div(F.sub(F.mul(F.mulInt(ct, 2 * n + 1), d[n]), F.mul(b, d[n - 1])), a);
  }
  const invSt = F.div(F.ONE, st);
  for (let n = 1; n <= nmax; ++n) {
    pi[n] = F.mul(d[n], invSt);
    const prev = n > 1 ? d[n - 1] : F.ZERO;
    const b = F.sqrt(F.fromInt(n * n - 1));
    tau[n] = F.mul(F.sub(F.mulInt(F.mul(ct, d[n]), n), F.mul(b, prev)), invSt);
  }
  return { d, pi, tau };
}

// Multiply A (M x K) by B (K x N) using WebGPU crtblas-webgpu.js when provided,
// or exact CPU f128 fallback (for Node tests / non-WebGPU browsers).
async function matmul128Batch(jobs, gpu, stats) {
  if (gpu) {
    const bufs = [];
    for (const job of jobs) {
      const { A, B, M, N, K } = job;
      const aBytes = new Uint8Array(M * K * 16);
      const bBytes = new Uint8Array(K * N * 16);
      for (let i = 0; i < M * K; ++i) F.writeBytes16(A[i], aBytes, i * 16);
      for (let i = 0; i < K * N; ++i) F.writeBytes16(B[i], bBytes, i * 16);
      const bufA = gpu.buffer(M * K), bufB = gpu.buffer(K * N), bufC = gpu.buffer(M * N);
      gpu.write(bufA, aBytes);
      gpu.write(bufB, bBytes);
      bufs.push({ bufA, bufB, bufC, M, N, K });
    }
    await gpu.device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (const b of bufs) {
      gpu.matmul({ buffer: b.bufA, row: b.K, col: 1 }, { buffer: b.bufB, row: b.N, col: 1 }, b.M, b.N, b.K, b.bufC, 113);
      stats.gpuCalls += 1;
      stats.gpuOps += 2 * b.M * b.N * b.K;
    }
    await gpu.device.queue.onSubmittedWorkDone();
    stats.gpuMs += performance.now() - t0;
    const results = [];
    for (const b of bufs) {
      const outBytes = await gpu.read(b.bufC, b.M * b.N);
      b.bufA.destroy(); b.bufB.destroy(); b.bufC.destroy();
      const out = new Array(b.M * b.N);
      for (let i = 0; i < b.M * b.N; ++i) out[i] = F.readBytes16(outBytes, i * 16);
      results.push(out);
    }
    return results;
  }
  return jobs.map(({ A, B, M, N, K }) => {
    const out = new Array(M * N);
    for (let i = 0; i < M; ++i) {
      for (let j = 0; j < N; ++j) {
        let s = F.ZERO;
        for (let k = 0; k < K; ++k) s = F.add(s, F.mul(A[i * K + k], B[k * N + j]));
        out[i * N + j] = s;
      }
    }
    return out;
  });
}

// Batched row-major GPU matmul: packs multiple (M x K) @ (K x N) into one giant call!
// Here J11..J22 share the exact same K = ng (or 2*ng) so one big matmul gives maximum GPU utilization!
function solveComplexLU128(dim, Are, Aim, bre, bim) {
  const A = new Array(dim * dim);
  const b = new Array(dim);
  for (let i = 0; i < dim * dim; ++i) A[i] = { r: Are[i], i: Aim[i] };
  for (let i = 0; i < dim; ++i) b[i] = { r: bre[i], i: bim[i] };

  for (let k = 0; k < dim; ++k) {
    let piv = k, mx = F.cAbs2(A[k * dim + k]);
    for (let i = k + 1; i < dim; ++i) {
      const v = F.cAbs2(A[i * dim + k]);
      if (F.cmp(v, mx) > 0) { mx = v; piv = i; }
    }
    if (piv !== k) {
      for (let j = k; j < dim; ++j) {
        const tmp = A[k * dim + j]; A[k * dim + j] = A[piv * dim + j]; A[piv * dim + j] = tmp;
      }
      const tb = b[k]; b[k] = b[piv]; b[piv] = tb;
    }
    const inv = F.cDiv({ r: F.ONE, i: F.ZERO }, A[k * dim + k]);
    for (let i = k + 1; i < dim; ++i) {
      const f = F.cMul(A[i * dim + k], inv);
      A[i * dim + k] = F.cZero;
      for (let j = k + 1; j < dim; ++j) A[i * dim + j] = F.cSub(A[i * dim + j], F.cMul(f, A[k * dim + j]));
      b[i] = F.cSub(b[i], F.cMul(f, b[k]));
    }
  }
  const x = new Array(dim);
  for (let i = dim - 1; i >= 0; --i) {
    let s = b[i];
    for (let k = i + 1; k < dim; ++k) s = F.cSub(s, F.cMul(A[i * dim + k], x[k]));
    x[i] = F.cDiv(s, A[i * dim + i]);
  }
  return { xre: x.map((z) => z.r), xim: x.map((z) => z.i) };
}

// Iterative refinement (matching refine.jl!): row/col power-of-2 scaling, FP64 LU, exact f128 residuals.
// Falls back to exact f128 LU when cond(Q) exceeds FP64's range!
function solveRefined128(dim, QR, QI, vR, vI, stats) {
  const rowExp = new Int32Array(dim);
  for (let i = 0; i < dim; ++i) {
    let me = -1000000;
    for (let j = 0; j < dim; ++j) {
      const er = QR[i * dim + j].m !== 0n ? F.exponent(QR[i * dim + j]) : -1000000;
      const ei = QI[i * dim + j].m !== 0n ? F.exponent(QI[i * dim + j]) : -1000000;
      if (er > me) me = er;
      if (ei > me) me = ei;
    }
    rowExp[i] = me === -1000000 ? 0 : -me;
  }
  const SR = new Array(dim * dim), SI = new Array(dim * dim), B_r = new Array(dim), B_i = new Array(dim);
  for (let i = 0; i < dim; ++i) {
    for (let j = 0; j < dim; ++j) {
      SR[i * dim + j] = F.ldexp(QR[i * dim + j], rowExp[i]);
      SI[i * dim + j] = F.ldexp(QI[i * dim + j], rowExp[i]);
    }
    B_r[i] = F.ldexp(vR[i], rowExp[i]);
    B_i[i] = F.ldexp(vI[i], rowExp[i]);
  }
  const colExp = new Int32Array(dim);
  for (let j = 0; j < dim; ++j) {
    let me = -1000000;
    for (let i = 0; i < dim; ++i) {
      const er = SR[i * dim + j].m !== 0n ? F.exponent(SR[i * dim + j]) : -1000000;
      const ei = SI[i * dim + j].m !== 0n ? F.exponent(SI[i * dim + j]) : -1000000;
      if (er > me) me = er;
      if (ei > me) me = ei;
    }
    colExp[j] = me === -1000000 ? 0 : -me;
    for (let i = 0; i < dim; ++i) {
      SR[i * dim + j] = F.ldexp(SR[i * dim + j], colExp[j]);
      SI[i * dim + j] = F.ldexp(SI[i * dim + j], colExp[j]);
    }
  }

  const s64R = new Float64Array(dim * dim), s64I = new Float64Array(dim * dim);
  for (let i = 0; i < dim * dim; ++i) { s64R[i] = F.toNumber(SR[i]); s64I[i] = F.toNumber(SI[i]); }
  const lu = solveFactorLU64(dim, s64R, s64I);
  if (!lu || !Number.isFinite(lu.condEst) || lu.condEst > 1e14) {
    stats.usedExactLu = true;
    return solveComplexLU128(dim, QR, QI, vR, vI);
  }

  // Solve S * y = B (then x_j = 2^(colExp[j]) * y_j)
  const yR = new Array(dim).fill(F.ZERO), yI = new Array(dim).fill(F.ZERO);
  let rR = B_r.slice(), rI = B_i.slice();
  let before = Infinity;
  for (let step = 0; step < 12; ++step) {
    let rmaxE = -1000000;
    for (let i = 0; i < dim; ++i) {
      if (rR[i].m !== 0n) rmaxE = Math.max(rmaxE, F.exponent(rR[i]));
      if (rI[i].m !== 0n) rmaxE = Math.max(rmaxE, F.exponent(rI[i]));
    }
    if (rmaxE === -1000000) break;
    const d64R = new Float64Array(dim), d64I = new Float64Array(dim);
    for (let i = 0; i < dim; ++i) {
      d64R[i] = F.toNumber(F.ldexp(rR[i], -rmaxE));
      d64I[i] = F.toNumber(F.ldexp(rI[i], -rmaxE));
    }
    const { xre: dr64, xim: di64 } = lu.solve(d64R, d64I);
    let maxD = 0, maxY = 0;
    for (let i = 0; i < dim; ++i) {
      yR[i] = F.add(yR[i], F.ldexp(F.fromNumber(dr64[i]), rmaxE));
      yI[i] = F.add(yI[i], F.ldexp(F.fromNumber(di64[i]), rmaxE));
      maxD = Math.max(maxD, Math.abs(dr64[i]), Math.abs(di64[i]));
      maxY = Math.max(maxY, Math.abs(F.toNumber(yR[i])), Math.abs(F.toNumber(yI[i])));
    }
    stats.refineSteps = step + 1;
    const rel = maxY > 0 ? (maxD * Math.pow(2, rmaxE)) / maxY : 0;
    if (!Number.isFinite(rel)) {
      stats.usedExactLu = true;
      return solveComplexLU128(dim, QR, QI, vR, vI);
    }
    if (step > 0 && rel > before / 4) {
      if (before < 1e-30) break;
      stats.usedExactLu = true;
      return solveComplexLU128(dim, QR, QI, vR, vI);
    }
    if (rel < 1e-33) break;
    before = rel;
    // Exact residual R = B - S * y
    for (let i = 0; i < dim; ++i) {
      let sr = F.ZERO, si = F.ZERO;
      for (let j = 0; j < dim; ++j) {
        const a = SR[i * dim + j], b = SI[i * dim + j], c = yR[j], d = yI[j];
        sr = F.add(sr, F.sub(F.mul(a, c), F.mul(b, d)));
        si = F.add(si, F.add(F.mul(a, d), F.mul(b, c)));
      }
      rR[i] = F.sub(B_r[i], sr);
      rI[i] = F.sub(B_i[i], si);
    }
  }
  const xre = new Array(dim), xim = new Array(dim);
  for (let j = 0; j < dim; ++j) {
    xre[j] = F.ldexp(yR[j], colExp[j]);
    xim[j] = F.ldexp(yI[j], colExp[j]);
  }
  return { xre, xim };
}

export async function solveTmatrix128(size, eps, nmax, ng, gpu = null) {
  const t0 = performance.now();
  const stats = { gpuMs: 0, gpuCalls: 0, gpuOps: 0, refineSteps: 0, usedExactLu: false };
  const sF = F.fromNumber(size), eF = F.fromNumber(eps);
  const c = F.div(sF, F.cbrt(F.mul(eF, eF)));
  const a = F.mul(eF, c);
  const invA2 = F.div(F.ONE, F.mul(a, a)), invC2 = F.div(F.ONE, F.mul(c, c));
  const diffInv = F.sub(invA2, invC2);

  const { x: gx, w: gw } = gaussLegendre128(ng);
  const M = nmax, dim = 2 * M;

  // Build factored matrices for ALL 8 quadrature integrals J11..J22 (real rJ and imag yJ) as ONE
  // single matrix product:
  //   Left  L  [8*M x ng]  -> Actually share K = 2*ng across all 4 blocks:
  //     Left  [4*M  x 2*ng]: row block 0 = (w*r2*jx, 0), 1 = (w*r2*djx, w*dr*nn*jx),
  //                          2 = (w*r2*jx, w*(dr/mr)*jx), 3 = (w*r2*djx, w*dr*nn*jx + ...)
  //   Even cleaner & 100% exact: pack 4 row-blocks for (jx, yx) = [8*M x ng] and 3 col-blocks [ng x 3*M]
  //   WAIT: rJ11/yJ11, rJ12/yJ12, rJ21/yJ21, rJ22/yJ22 all share right-hand factors depending on (g, j)!
  //   Each integral is a sum of 1..3 terms of (row_factor(i, g)) * (col_factor(g, j)):
  //     A_k (2*M x ng) * B_k (ng x M):
  //       Term A (g2, [r2*jx, r2*yx])         -> J11
  //       Term B (g1, [r2*djx, r2*dyx])       -> J12 (part 1)
  //       Term C (dn*tnp, [dr*nn*jx, dr*nn*yx]) -> J12 (part 2)
  //       Term D (g1, [r2*jx, r2*yx])         -> J21 (part 1)
  //       Term E (tn*dnp, [(dr/mr)*jx, (dr/mr)*yx]) -> J21 (part 2)
  //       Term F (g2, [r2*djx, r2*dyx])       -> J22 (part 1)
  //       Term G (dn*pnp, [dr*nn*jx, dr*nn*yx]) -> J22 (part 2)
  //       Term H (pn*dnp, [(dr/mr)*djx, (dr/mr)*dyx]) -> J22 (part 3)
  //   Factor out g1 = pn*pnp + tn*tnp, g2 = pn*tnp + tn*pnp by putting (pn, tn) on left and (pnp, tnp) on right!
  //   That packs ALL 8 matrices (rJ11..yJ22) into just 4 compact GPU matmuls of size (2*M x 2*ng) @ (2*ng x M)!!
  const K2 = 2 * ng;
  const B_p = new Array(K2 * M); // [0..ng-1]: pnp*jyn; [ng..2ng-1]: tnp*jyn
  const B_t = new Array(K2 * M); // [0..ng-1]: tnp*jyn; [ng..2ng-1]: pnp*jyn
  const B_dp = new Array(K2 * M); // [0..ng-1]: pnp*djyn; [ng..2ng-1]: tnp*djyn
  const B_dt = new Array(K2 * M); // [0..ng-1]: tnp*djyn; [ng..2ng-1]: pnp*djyn
  const B_nt = new Array(ng * M); // tnp * jyn
  const B_np = new Array(ng * M); // pnp * jyn
  const B_nd = new Array(ng * M); // nnp * dnp * jyn
  const B_ndp = new Array(ng * M); // pnp * djyn

  const L_11 = new Array(2 * M * K2); // rJ11, yJ11 with B_t
  const L_12 = new Array(2 * M * K2); // rJ12a, yJ12a with B_p
  const L_21 = new Array(2 * M * K2); // rJ21a, yJ21a with B_dp
  const L_22 = new Array(2 * M * K2); // rJ22a, yJ22a with B_dt
  const L_12b = new Array(2 * M * ng); // with B_nt
  const L_21b = new Array(2 * M * ng); // with B_nd
  const L_22b = new Array(2 * M * ng); // with B_ndp
  const L_22c = new Array(2 * M * ng); // with B_nd

  const invMR = F.div(F.ONE, MR_F128);
  const nnArr = new Array(M);
  for (let i = 0; i < M; ++i) nnArr[i] = F.fromInt((i + 1) * (i + 2));

  for (let g = 0; g < ng; ++g) {
    const ct = gx[g], wt = gw[g];
    const st = F.sqrt(F.sub(F.ONE, F.mul(ct, ct)));
    const r = F.div(F.ONE, F.sqrt(F.add(F.mul(F.mul(st, st), invA2), F.mul(F.mul(ct, ct), invC2))));
    const dr = F.neg(F.mul(F.mul(F.mul(F.mul(r, r), r), F.mul(st, ct)), diffInv));
    const x = r, y = F.mul(MR_F128, r);
    const invX = F.div(F.ONE, x), invY = F.div(F.ONE, y);
    const wr2 = F.mul(wt, F.mul(r, r));
    const wdr = F.mul(wt, dr);
    const wdrMR = F.mul(wdr, invMR);

    const { j: jx, y: yx } = sphBessel128(nmax, x);
    const { j: jy } = sphBessel128(nmax, y);
    const { d, pi, tau } = wignerM1_128(nmax, ct, st);

    for (let j = 0; j < M; ++j) {
      const np = j + 1;
      const djyn = F.sub(jy[np - 1], F.mul(F.mulInt(invY, np), jy[np]));
      const pnp = pi[np], tnp = tau[np], dnp = d[np], jyn = jy[np];
      B_p[g * M + j] = F.mul(pnp, jyn);
      B_p[(ng + g) * M + j] = F.mul(tnp, jyn);
      B_t[g * M + j] = F.mul(tnp, jyn);
      B_t[(ng + g) * M + j] = F.mul(pnp, jyn);
      B_dp[g * M + j] = F.mul(pnp, djyn);
      B_dp[(ng + g) * M + j] = F.mul(tnp, djyn);
      B_dt[g * M + j] = F.mul(tnp, djyn);
      B_dt[(ng + g) * M + j] = F.mul(pnp, djyn);
      B_nt[g * M + j] = F.mul(tnp, jyn);
      B_np[g * M + j] = F.mul(pnp, jyn);
      B_nd[g * M + j] = F.mul(F.mul(nnArr[j], dnp), jyn);
      B_ndp[g * M + j] = F.mul(pnp, djyn);
    }

    for (let i = 0; i < M; ++i) {
      const n = i + 1, nn = nnArr[i];
      const djxn = F.sub(jx[n - 1], F.mul(F.mulInt(invX, n), jx[n]));
      const dyxn = F.sub(yx[n - 1], F.mul(F.mulInt(invX, n), yx[n]));
      const pn = pi[n], tn = tau[n], dn = d[n], jxn = jx[n], yxn = yx[n];

      const rA = i, rB = M + i;
      const wpj = F.mul(wr2, F.mul(pn, jxn)), wtj = F.mul(wr2, F.mul(tn, jxn));
      const wpy = F.mul(wr2, F.mul(pn, yxn)), wty = F.mul(wr2, F.mul(tn, yxn));
      const wpdj = F.mul(wr2, F.mul(pn, djxn)), wtdj = F.mul(wr2, F.mul(tn, djxn));
      const wpdy = F.mul(wr2, F.mul(pn, dyxn)), wtdy = F.mul(wr2, F.mul(tn, dyxn));

      L_11[rA * K2 + g] = wpj; L_11[rA * K2 + ng + g] = wtj;
      L_11[rB * K2 + g] = wpy; L_11[rB * K2 + ng + g] = wty;

      L_12[rA * K2 + g] = wpdj; L_12[rA * K2 + ng + g] = wtdj;
      L_12[rB * K2 + g] = wpdy; L_12[rB * K2 + ng + g] = wtdy;

      L_21[rA * K2 + g] = wpj; L_21[rA * K2 + ng + g] = wtj;
      L_21[rB * K2 + g] = wpy; L_21[rB * K2 + ng + g] = wty;

      L_22[rA * K2 + g] = wpdj; L_22[rA * K2 + ng + g] = wtdj;
      L_22[rB * K2 + g] = wpdy; L_22[rB * K2 + ng + g] = wtdy;

      const wdrNNdn = F.mul(F.mul(wdr, nn), dn);
      L_12b[rA * ng + g] = F.mul(wdrNNdn, jxn);
      L_12b[rB * ng + g] = F.mul(wdrNNdn, yxn);
      L_21b[rA * ng + g] = F.mul(F.mul(wdrMR, tn), jxn);
      L_21b[rB * ng + g] = F.mul(F.mul(wdrMR, tn), yxn);
      L_22b[rA * ng + g] = F.mul(wdrNNdn, jxn);
      L_22b[rB * ng + g] = F.mul(wdrNNdn, yxn);
      L_22c[rA * ng + g] = F.mul(F.mul(wdrMR, pn), djxn);
      L_22c[rB * ng + g] = F.mul(F.mul(wdrMR, pn), dyxn);
    }
  }
  void B_np;

  // Compute all 8 quadrature blocks on the GPU in one batched submission (crtblas-webgpu.js f128)!
  const [J11, J12a, J12b, J21a, J21b, J22a, J22b, J22c] = await matmul128Batch([
    { A: L_11,  B: B_t,   M: 2 * M, N: M, K: K2 },
    { A: L_12,  B: B_p,   M: 2 * M, N: M, K: K2 },
    { A: L_12b, B: B_nt,  M: 2 * M, N: M, K: ng },
    { A: L_21,  B: B_dp,  M: 2 * M, N: M, K: K2 },
    { A: L_21b, B: B_nd,  M: 2 * M, N: M, K: ng },
    { A: L_22,  B: B_dt,  M: 2 * M, N: M, K: K2 },
    { A: L_22b, B: B_ndp, M: 2 * M, N: M, K: ng },
    { A: L_22c, B: B_nd,  M: 2 * M, N: M, K: ng },
  ], gpu, stats);

  // Assemble Q and P (2M x 2M complex)
  const QR = new Array(dim * dim), QI = new Array(dim * dim);
  const PR = new Array(dim * dim), PI_m = new Array(dim * dim);
  for (let i = 0; i < M; ++i) {
    const n = i + 1;
    const rA = i, rB = M + i;
    for (let j = 0; j < M; ++j) {
      const np = j + 1;
      const fac = F.ldexp(F.sqrt(F.div(F.fromInt((2 * n + 1) * (2 * np + 1)), F.fromInt(n * (n + 1) * np * (np + 1)))), -1);
      const iA = rA * M + j, iB = rB * M + j;

      const r11 = J11[iA], y11 = J11[iB];
      const r12 = F.add(J12a[iA], J12b[iA]), y12 = F.add(J12a[iB], J12b[iB]);
      const r21 = F.add(J21a[iA], J21b[iA]), y21 = F.add(J21a[iB], J21b[iB]);
      const r22 = F.add(F.add(J22a[iA], J22b[iA]), J22c[iA]), y22 = F.add(F.add(J22a[iB], J22b[iB]), J22c[iB]);

      const re11 = F.sub(r12, F.mul(MR_F128, r21)), im11 = F.sub(y12, F.mul(MR_F128, y21));
      const re22 = F.sub(F.mul(MR_F128, r12), r21), im22 = F.sub(F.mul(MR_F128, y12), y21);
      const re12 = F.add(F.mul(MR_F128, r11), r22), im12 = F.add(F.mul(MR_F128, y11), y22);
      const re21 = F.add(r11, F.mul(MR_F128, r22)), im21 = F.add(y11, F.mul(MR_F128, y22));

      const k11 = i * dim + j, k12 = i * dim + M + j, k21 = (M + i) * dim + j, k22 = (M + i) * dim + M + j;
      QR[k11] = F.mul(fac, im11); QI[k11] = F.neg(F.mul(fac, re11));
      QR[k22] = F.mul(fac, im22); QI[k22] = F.neg(F.mul(fac, re22));
      QR[k12] = F.neg(F.mul(fac, re12)); QI[k12] = F.neg(F.mul(fac, im12));
      QR[k21] = F.neg(F.mul(fac, re21)); QI[k21] = F.neg(F.mul(fac, im21));

      PR[k11] = F.ZERO; PI_m[k11] = F.mul(fac, re11);
      PR[k22] = F.ZERO; PI_m[k22] = F.mul(fac, re22);
      PR[k12] = F.mul(fac, re12); PI_m[k12] = F.ZERO;
      PR[k21] = F.mul(fac, re21); PI_m[k21] = F.ZERO;
    }
  }

  const vR = new Array(dim), vI = new Array(dim);
  for (let i = 0; i < M; ++i) {
    const n = i + 1, amp = F.sqrt(F.fromInt(2 * n + 1)), rmod = n & 3;
    const pr = rmod === 0 ? amp : rmod === 2 ? F.neg(amp) : F.ZERO;
    const pim = rmod === 1 ? amp : rmod === 3 ? F.neg(amp) : F.ZERO;
    vR[i] = pr; vI[i] = pim; vR[M + i] = pr; vI[M + i] = pim;
  }

  // Solve Q * u = v_inc using FP64-preconditioned iterative refinement (or exact FP128 LU if cond > 1e14)
  const { xre: uR, xim: uI } = solveRefined128(dim, QR, QI, vR, vI, stats);

  // v_sca = P * u
  const sR = new Array(dim), sI = new Array(dim);
  for (let i = 0; i < dim; ++i) {
    let rr = F.ZERO, ri = F.ZERO;
    for (let j = 0; j < dim; ++j) {
      const pr = PR[i * dim + j], pi_ = PI_m[i * dim + j];
      rr = F.add(rr, F.sub(F.mul(pr, uR[j]), F.mul(pi_, uI[j])));
      ri = F.add(ri, F.add(F.mul(pr, uI[j]), F.mul(pi_, uR[j])));
    }
    sR[i] = rr; sI[i] = ri;
  }

  let csca = F.ZERO, cext = F.ZERO;
  for (let i = 0; i < dim; ++i) {
    csca = F.add(csca, F.add(F.mul(sR[i], sR[i]), F.mul(sI[i], sI[i])));
    cext = F.sub(cext, F.add(F.mul(sR[i], vR[i]), F.mul(sI[i], vI[i])));
  }
  csca = F.mul(csca, F.TWO_PI);
  cext = F.mul(cext, F.TWO_PI);
  const cscaD = F.toNumber(csca), cextD = F.toNumber(cext);
  const relErr = F.toNumber(F.div(F.abs(F.sub(cext, csca)), F.abs(cext)));
  const intensity = angularIntensity64(nmax, Float64Array.from(sR, F.toNumber), Float64Array.from(sI, F.toNumber), 181);
  return { csca: cscaD, cext: cextD, relErr, intensity, stats, ms: performance.now() - t0 };
}
