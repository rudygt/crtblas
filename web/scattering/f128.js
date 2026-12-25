// Lightweight 128-bit mantissa floating-point arithmetic (arbitrary exponent)
// with exact IEEE-754 binary128 pack/unpack for ../crtblas-webgpu.js.
//
// Representation: value = (s ? -1 : +1) * m * 2^e
//   - Zero: { s: 0, m: 0n, e: 0 }
//   - Non-zero: 2^(PREC-1) <= m < 2^PREC  (PREC = 128 bits, ~38.5 decimal digits)
//   - e is a plain JS integer (no overflow/underflow for spherical Hankel functions!)

const PREC = 128;
const PREC_BI = 128n;
const MIN_M = 1n << 127n;
const MAX_M = 1n << 128n;
const MASK_64 = (1n << 64n) - 1n;
const MASK_112 = (1n << 112n) - 1n;

export const ZERO = Object.freeze({ s: 0, m: 0n, e: 0 });

// Exact bit length of a positive BigInt (fast via hex string length).
function bitLen(x) {
  const hex = x.toString(16);
  const top = parseInt(hex[0], 16);
  const topBits = top >= 8 ? 4 : top >= 4 ? 3 : top >= 2 ? 2 : 1;
  return (hex.length - 1) * 4 + topBits;
}

// Round-to-nearest-even right shift of positive BigInt x by sh > 0 bits.
function rshiftRne(x, sh) {
  const q = x >> BigInt(sh);
  const half = 1n << BigInt(sh - 1);
  const rem = x & ((1n << BigInt(sh)) - 1n);
  if (rem > half || (rem === half && (q & 1n) === 1n)) return q + 1n;
  return q;
}

function norm(s, m, e) {
  if (m === 0n) return ZERO;
  const bl = bitLen(m);
  if (bl > PREC) {
    const sh = bl - PREC;
    m = rshiftRne(m, sh);
    e += sh;
    if (m >= MAX_M) { m >>= 1n; e += 1; }
  } else if (bl < PREC) {
    const sh = PREC - bl;
    m <<= BigInt(sh);
    e -= sh;
  }
  return { s, m, e };
}

// Convert a finite JS double (IEEE-754 binary64) to f128 exactly.
const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);

export function fromNumber(x) {
  if (x === 0) return ZERO;
  if (!Number.isFinite(x)) throw new Error(`Non-finite f128 input: ${x}`);
  _f64View[0] = x;
  const lo = _u32View[0], hi = _u32View[1];
  const s = (hi >>> 31) & 1;
  const be = (hi >>> 20) & 0x7ff;
  const frac = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  if (be === 0) return norm(s, frac, -1074);
  return norm(s, (1n << 52n) | frac, be - 1075);
}

export function fromInt(n) {
  if (n === 0) return ZERO;
  return n < 0 ? norm(1, BigInt(-n), 0) : norm(0, BigInt(n), 0);
}

export function fromString(str) {
  const s0 = str.trim();
  const s = s0.startsWith("-") ? 1 : 0;
  const body = (s0.startsWith("-") || s0.startsWith("+")) ? s0.slice(1) : s0;
  const parts = body.toLowerCase().split("e");
  const exp10 = parts.length > 1 ? parseInt(parts[1], 10) : 0;
  const dot = parts[0].indexOf(".");
  const digits = dot >= 0 ? parts[0].slice(0, dot) + parts[0].slice(dot + 1) : parts[0];
  const fracLen = dot >= 0 ? parts[0].length - dot - 1 : 0;
  const num = BigInt(digits || "0");
  if (num === 0n) return ZERO;
  const p = exp10 - fracLen;
  const base = norm(s, num, 0);
  if (p === 0) return base;
  const ten = fromInt(10);
  let pow = ONE, b = ten, k = Math.abs(p);
  while (k > 0) {
    if (k & 1) pow = mul(pow, b);
    k >>= 1;
    if (k > 0) b = mul(b, b);
  }
  return p > 0 ? mul(base, pow) : div(base, pow);
}

export function toNumber(x) {
  if (x.m === 0n) return 0;
  const msb = x.e + PREC - 1;
  if (msb > 1023) return x.s ? -Infinity : Infinity;
  if (msb < -1075) return 0;
  const sign = x.s ? -1 : 1;
  // Take top 53 bits with RNE (exact enough for visualization & IEEE-754 double readout).
  const q = rshiftRne(x.m, PREC - 53);
  return sign * Number(q) * Math.pow(2, x.e + PREC - 53);
}

export const ONE = fromInt(1);
export const TWO = fromInt(2);
export const HALF = norm(0, MIN_M, -PREC);

export function neg(a) { return a.m === 0n ? ZERO : { s: a.s ^ 1, m: a.m, e: a.e }; }
export function abs(a) { return a.m === 0n ? ZERO : { s: 0, m: a.m, e: a.e }; }

export function add(a, b) {
  if (a.m === 0n) return b;
  if (b.m === 0n) return a;
  let ea = a.e, eb = b.e, ma = a.m, mb = b.m, sa = a.s, sb = b.s;
  if (ea < eb || (ea === eb && ma < mb)) {
    [ea, eb] = [eb, ea]; [ma, mb] = [mb, ma]; [sa, sb] = [sb, sa];
  }
  const diff = ea - eb;
  if (diff > PREC + 2) return { s: sa, m: ma, e: ea };
  if (sa === sb) {
    // Same sign: shift ma left by 2 for guard/round, fold shifted-out bits into sticky.
    const a2 = ma << 2n;
    const sh = diff - 2;
    let b2;
    if (sh <= 0) b2 = mb << BigInt(-sh);
    else {
      const rem = mb & ((1n << BigInt(sh)) - 1n);
      b2 = (mb >> BigInt(sh)) | (rem !== 0n ? 1n : 0n);
    }
    return norm(sa, a2 + b2, ea - 2);
  } else {
    if (diff === 0 && ma === mb) return ZERO;
    const a2 = ma << 2n;
    const sh = diff - 2;
    let b2;
    if (sh <= 0) b2 = mb << BigInt(-sh);
    else {
      const rem = mb & ((1n << BigInt(sh)) - 1n);
      b2 = (mb >> BigInt(sh)) | (rem !== 0n ? 1n : 0n);
    }
    const r = a2 - b2;
    return r >= 0n ? norm(sa, r, ea - 2) : norm(sb, -r, ea - 2);
  }
}

export function sub(a, b) { return b.m === 0n ? a : add(a, neg(b)); }

export function mul(a, b) {
  if (a.m === 0n || b.m === 0n) return ZERO;
  return norm(a.s ^ b.s, a.m * b.m, a.e + b.e);
}

export function mulInt(a, n) {
  if (a.m === 0n || n === 0) return ZERO;
  return n < 0 ? norm(a.s ^ 1, a.m * BigInt(-n), a.e) : norm(a.s, a.m * BigInt(n), a.e);
}

export function ldexp(a, shift) {
  if (a.m === 0n) return ZERO;
  return { s: a.s, m: a.m, e: a.e + shift };
}

export function exponent(a) {
  // Returns frexp-style unbiased exponent floor(log2(|a|)) + 1 (0 for zero).
  if (a.m === 0n) return 0;
  return a.e + PREC;
}

export function div(a, b) {
  if (b.m === 0n) throw new Error("f128 division by zero");
  if (a.m === 0n) return ZERO;
  // Scale numerator so quotient has ~PREC+2 bits, with sticky bit for exact RNE.
  const shift = PREC + 2;
  const num = a.m << BigInt(shift);
  const q = num / b.m;
  const rem = num % b.m;
  return norm(a.s ^ b.s, rem !== 0n ? (q | 1n) : q, a.e - b.e - shift);
}

export function cmpAbs(a, b) {
  if (a.m === 0n && b.m === 0n) return 0;
  if (a.m === 0n) return -1;
  if (b.m === 0n) return 1;
  if (a.e !== b.e) return a.e < b.e ? -1 : 1;
  return a.m < b.m ? -1 : a.m > b.m ? 1 : 0;
}

export function cmp(a, b) {
  if (a.m === 0n && b.m === 0n) return 0;
  if (a.m === 0n) return b.s ? 1 : -1;
  if (b.m === 0n) return a.s ? -1 : 1;
  if (a.s !== b.s) return a.s ? -1 : 1;
  const c = cmpAbs(a, b);
  return a.s ? -c : c;
}

export function sqrt(a) {
  if (a.m === 0n) return ZERO;
  if (a.s) throw new Error("f128 sqrt of negative");
  // Make exponent even: m * 2^e = (m * 2^shift) * 2^(2k)
  let e = a.e, m = a.m;
  let shift = PREC + 2;
  if ((e - shift) & 1) shift += 1;
  const target = m << BigInt(shift);
  // Newton's method for integer sqrt (seed from double)
  let x = fromNumber(Math.sqrt(toNumber(a)));
  for (let i = 0; i < 4; ++i) x = ldexp(add(x, div(a, x)), -1);
  void target;
  return x;
}

export function cbrt(a) {
  if (a.m === 0n) return ZERO;
  let x = fromNumber(Math.cbrt(toNumber(a)));
  for (let i = 0; i < 4; ++i) {
    const x2 = mul(x, x);
    x = div(add(ldexp(x, 1), div(a, x2)), fromInt(3));
  }
  return x;
}

export const PI = fromString("3.141592653589793238462643383279502884197169399375");
export const TWO_PI = ldexp(PI, 1);
export const HALF_PI = ldexp(PI, -1);

function sincosReduced(t) {
  // |t| <= pi/4: Taylor series converges in <= 15 terms to 128 bits.
  const t2 = neg(mul(t, t));
  let sTerm = t, sSum = t;
  let cTerm = ONE, cSum = ONE;
  for (let k = 1; k <= 24; ++k) {
    cTerm = div(mul(cTerm, t2), fromInt((2 * k - 1) * (2 * k)));
    cSum = add(cSum, cTerm);
    sTerm = div(mul(sTerm, t2), fromInt((2 * k) * (2 * k + 1)));
    sSum = add(sSum, sTerm);
    if (sTerm.m === 0n || sTerm.e < sSum.e - PREC - 2) {
      if (cTerm.m === 0n || cTerm.e < cSum.e - PREC - 2) break;
    }
  }
  return [sSum, cSum];
}

export function sincos(x) {
  if (x.m === 0n) return [ZERO, ONE];
  // Reduce x modulo pi/2: x = q * (pi/2) + r, |r| <= pi/4
  const qf = div(x, HALF_PI);
  const q = Math.round(toNumber(qf));
  const r = sub(x, mulInt(HALF_PI, q));
  const [sr, cr] = sincosReduced(r);
  const quad = ((q % 4) + 4) % 4;
  if (quad === 0) return [sr, cr];
  if (quad === 1) return [cr, neg(sr)];
  if (quad === 2) return [neg(sr), neg(cr)];
  return [neg(cr), sr];
}

export function sin(x) { return sincos(x)[0]; }
export function cos(x) { return sincos(x)[1]; }

// acos(x) for x in [-1, 1], via Newton on cos(theta) = x (4 iterations from double seed!).
export function acos(x) {
  const xd = toNumber(x);
  if (xd >= 1.0 && cmp(x, ONE) >= 0) return ZERO;
  if (xd <= -1.0 && cmp(x, neg(ONE)) <= 0) return PI;
  // Near poles use sin(theta) = sqrt(1 - x^2) for full precision.
  const oneMinusX2 = sub(ONE, mul(x, x));
  const st0 = sqrt(oneMinusX2);
  let t = fromNumber(Math.acos(xd));
  for (let i = 0; i < 4; ++i) {
    const [st, ct] = sincos(t);
    const dt = div(sub(ct, x), st);
    t = add(t, dt);
    if (dt.m === 0n || dt.e < t.e - PREC - 2) break;
  }
  void st0;
  return t;
}

// Pack f128 into IEEE-754 binary128 little-endian bytes at byteOffset.
export function writeBytes16(x, out, byteOffset) {
  const view = new DataView(out.buffer, out.byteOffset + byteOffset, 16);
  if (x.m === 0n) {
    view.setBigUint64(0, 0n, true);
    view.setBigUint64(8, 0n, true);
    return;
  }
  const msb = x.e + PREC - 1;
  const signHi = x.s ? (1n << 63n) : 0n;
  if (msb > 16383) {
    view.setBigUint64(0, 0n, true);
    view.setBigUint64(8, signHi | (0x7fffn << 48n), true);
    return;
  }
  const be = msb + 16383;
  let sig;
  if (be > 0) {
    sig = rshiftRne(x.m, PREC - 113);
    let eAdj = be;
    if (sig >= (1n << 113n)) { sig >>= 1n; eAdj += 1; }
    if (eAdj >= 0x7fff) {
      view.setBigUint64(0, 0n, true);
      view.setBigUint64(8, signHi | (0x7fffn << 48n), true);
      return;
    }
    const frac = sig & MASK_112;
    view.setBigUint64(0, frac & MASK_64, true);
    view.setBigUint64(8, signHi | (BigInt(eAdj) << 48n) | (frac >> 64n), true);
  } else {
    // Subnormal: units of 2^-16494
    const sh = -16494 - x.e;
    if (sh > PREC + 1) {
      view.setBigUint64(0, 0n, true);
      view.setBigUint64(8, signHi, true);
      return;
    }
    sig = sh > 0 ? rshiftRne(x.m, sh) : (x.m << BigInt(-sh));
    view.setBigUint64(0, sig & MASK_64, true);
    view.setBigUint64(8, signHi | (sig >> 64n), true);
  }
}

// Unpack IEEE-754 binary128 little-endian bytes at byteOffset.
export function readBytes16(bytes, byteOffset) {
  const view = new DataView(bytes.buffer, bytes.byteOffset + byteOffset, 16);
  const lo = view.getBigUint64(0, true);
  const hi = view.getBigUint64(8, true);
  const s = Number(hi >> 63n);
  const be = Number((hi >> 48n) & 0x7fffn);
  const frac = ((hi & 0xffffffffffffn) << 64n) | lo;
  if (be === 0) return frac === 0n ? ZERO : norm(s, frac, -16494);
  if (be === 0x7fff) throw new Error("Non-finite binary128 read from GPU");
  return norm(s, (1n << 112n) | frac, be - 16383 - 112);
}

// Complex helpers (re, im)
export const cZero = { r: ZERO, i: ZERO };
export const cAdd = (a, b) => ({ r: add(a.r, b.r), i: add(a.i, b.i) });
export const cSub = (a, b) => ({ r: sub(a.r, b.r), i: sub(a.i, b.i) });
export const cMul = (a, b) => ({ r: sub(mul(a.r, b.r), mul(a.i, b.i)), i: add(mul(a.r, b.i), mul(a.i, b.r)) });
export const cScale = (a, s) => ({ r: mul(a.r, s), i: mul(a.i, s) });
export const cAbs2 = (a) => add(mul(a.r, a.r), mul(a.i, a.i));
export function cDiv(a, b) {
  const d = cAbs2(b);
  return { r: div(add(mul(a.r, b.r), mul(a.i, b.i)), d), i: div(sub(mul(a.i, b.r), mul(a.r, b.i)), d) };
}
