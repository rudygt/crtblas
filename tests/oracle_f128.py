#!/usr/bin/env python3
"""Independent CPU reference & exact-rational oracle for crtblas FP128 (IEEE-754 binary128).

34 pairwise coprime moduli <= 256 (product M ~ 2^254.9536 < 2^255).
Supports exact single-step IEEE-754 binary128 round-to-nearest-even across the full
15-bit exponent range (normals, subnormals down to 2^-16494, +/-Inf, +/-0.0).
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction
import numpy as np

# 34 pairwise coprime moduli <= 256:
# 256=2^8, 253=11*23, 249=3*83, 247=13*19, 235=5*47, 217=7*31, plus 28 largest primes 103..251.
# log2(M) = 254.9536... (< 255 bits -> |S| < M/2 < 2^254 fits strictly in 4 x uint64).
MODULI34: tuple[int, ...] = (
    256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193,
    191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103,
)
NUM_MODULI34 = len(MODULI34)


def _verify_moduli() -> int:
    for i in range(NUM_MODULI34):
        for j in range(i + 1, NUM_MODULI34):
            assert math.gcd(MODULI34[i], MODULI34[j]) == 1
    M = 1
    for m in MODULI34:
        M *= m
    return M


M34_PROD = _verify_moduli()
M34_PARTIALS = tuple(M34_PROD // m for m in MODULI34)
M34_INVERSES = tuple(pow(M34_PARTIALS[i] % MODULI34[i], -1, MODULI34[i]) for i in range(NUM_MODULI34))


def choose_scale_bits_f128(K: int) -> int:
    """Choose integer magnitude bits P in [114, 120] so K * 2^(2P) < M34 / 4.
    log2(M34) = 254.9536 => require 2P + log2(K) <= 252.5.
    """
    if K <= 1:
        return 120
    max_bits = int(math.floor((252.5 - math.log2(float(K))) * 0.5))
    return min(120, max(114, max_bits))


def f128_to_fraction(lo: int, hi: int) -> Fraction:
    """Exact rational value of IEEE-754 binary128 (lo, hi) uint64 pair."""
    sign = (hi >> 63) & 1
    be = (hi >> 48) & 0x7FFF
    frac = ((hi & ((1 << 48) - 1)) << 64) | lo
    if be == 0x7FFF:
        raise ValueError("NaN/Inf in f128_to_fraction")
    if be == 0:
        if frac == 0:
            return Fraction(0)
        val = Fraction(frac) * (Fraction(2) ** -16494)
    else:
        sig = (1 << 112) | frac
        val = Fraction(sig) * (Fraction(2) ** (be - 16383 - 112))
    return -val if sign else val


def fraction_to_f128(x: Fraction) -> tuple[int, int]:
    """Convert exact Fraction to IEEE-754 binary128 (lo, hi) with single-step RNE."""
    if x == 0:
        return (0, 0)
    neg = x < 0
    if neg:
        x = -x
    # Find floor(log2(x))
    n, d = x.numerator, x.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
    else:
        if (n << (-e)) < d:
            e -= 1
    # Now 2^e <= x < 2^(e+1)
    be_raw = e + 16383
    sign_hi = (1 << 63) if neg else 0

    if be_raw <= 0:
        # Subnormal: round x * 2^16494 to nearest even integer
        # x * 2^16494 = (n << 16494) / d
        num = n << 16494
        q, rem = divmod(num, d)
        twice = rem * 2
        if twice > d or (twice == d and (q & 1)):
            q += 1
        lo = q & ((1 << 64) - 1)
        hi = sign_hi | (q >> 64)
        return (lo, hi)

    # Normal: round x * 2^(112 - e) to 113-bit significand
    shift = 112 - e
    if shift >= 0:
        num = n << shift
        den = d
    else:
        num = n
        den = d << (-shift)
    q, rem = divmod(num, den)
    twice = rem * 2
    if twice > den or (twice == den and (q & 1)):
        q += 1
    if q == (1 << 113):
        q >>= 1
        be_raw += 1
    if be_raw >= 0x7FFF:
        return (0, sign_hi | (0x7FFF << 48))
    frac = q & ((1 << 112) - 1)
    lo = frac & ((1 << 64) - 1)
    hi = sign_hi | (be_raw << 48) | (frac >> 64)
    return (lo, hi)


def int_ldexp_f128_exact(val: int, exp_shift: int) -> tuple[int, int]:
    """Exact single-step IEEE-754 binary128 RNE for val * 2^exp_shift."""
    if val == 0:
        return (0, 0)
    neg = val < 0
    w = -val if neg else val
    hb = w.bit_length() - 1
    be_raw = hb + exp_shift + 16383
    sign_hi = (1 << 63) if neg else 0

    def rshift_rne(x: int, s: int) -> int:
        q = x >> s
        rem = x & ((1 << s) - 1)
        half = 1 << (s - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        return q

    if be_raw <= 0:
        s_sub = -16494 - exp_shift
        if s_sub <= 0:
            sub = w << (-s_sub)
        else:
            sub = rshift_rne(w, s_sub)
        lo = sub & ((1 << 64) - 1)
        hi = sign_hi | (sub >> 64)
        return (lo, hi)

    if hb <= 112:
        sig = w << (112 - hb)
    else:
        sig = rshift_rne(w, hb - 112)
        if sig == (1 << 113):
            sig >>= 1
            be_raw += 1

    if be_raw >= 0x7FFF:
        return (0, sign_hi | (0x7FFF << 48))

    frac = sig & ((1 << 112) - 1)
    lo = frac & ((1 << 64) - 1)
    hi = sign_hi | (be_raw << 48) | (frac >> 64)
    return (lo, hi)


def split_f128_rows(mat_u64: np.ndarray, P: int) -> tuple[np.ndarray, np.ndarray]:
    """Split mat_u64 of shape (R, K, 2) [lo, hi] into row exps and 34 int8 residue planes."""
    R, K, _ = mat_u64.shape
    exps = np.zeros(R, dtype=np.int32)
    planes = np.zeros((NUM_MODULI34, R, K), dtype=np.int8)

    for r in range(R):
        best = None
        for k in range(K):
            lo = int(mat_u64[r, k, 0])
            hi_abs = int(mat_u64[r, k, 1]) & 0x7FFFFFFFFFFFFFFF
            be = (hi_abs >> 48) & 0x7FFF
            if be != 0:
                e = be - 16382
            elif (hi_abs | lo) != 0:
                frac = (hi_abs << 64) | lo
                e = (frac.bit_length() - 1) - 16493
            else:
                continue
            if best is None or e > best:
                best = e
        if best is None:
            exps[r] = 0
            continue
        row_exp = best
        exps[r] = row_exp

        for k in range(K):
            lo = int(mat_u64[r, k, 0])
            hi = int(mat_u64[r, k, 1])
            neg = (hi >> 63) != 0
            hi_abs = hi & 0x7FFFFFFFFFFFFFFF
            be = (hi_abs >> 48) & 0x7FFF
            if be != 0:
                m113 = (1 << 112) | ((hi_abs & ((1 << 48) - 1)) << 64) | lo
                shift = be - 16495 + P - row_exp
            elif (hi_abs | lo) != 0:
                m113 = (hi_abs << 64) | lo
                shift = -16494 + P - row_exp
            else:
                continue
            if shift >= 0:
                mag = m113 << shift
            elif shift > -113:
                mag = m113 >> (-shift)
            else:
                continue
            # Channel 0 (mod 256)
            b0 = mag & 0xFF
            if neg:
                b0 = (-b0) & 0xFF
            planes[0, r, k] = b0 - 256 if b0 >= 128 else b0
            for c in range(1, NUM_MODULI34):
                m = MODULI34[c]
                s = mag % m
                if neg and s != 0:
                    s = m - s
                planes[c, r, k] = s - m if s > (m // 2) else s

    return exps, planes


def cpu_ozaki_qgemm(A_u64: np.ndarray, B_u64: np.ndarray, P: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """CPU reference Ozaki-II FP128 QGEMM. A_u64: (M, K, 2), B_u64: (K, N, 2) -> (sums[34,M,N], C[M,N,2])."""
    M, K, _ = A_u64.shape
    K2, N, _ = B_u64.shape
    assert K == K2
    if P is None:
        P = choose_scale_bits_f128(K)
    exp_a, planes_a = split_f128_rows(A_u64, P)
    exp_b, planes_b_t = split_f128_rows(np.ascontiguousarray(B_u64.transpose(1, 0, 2)), P)

    raw_sums = np.empty((NUM_MODULI34, M, N), dtype=np.int32)
    for c in range(NUM_MODULI34):
        raw_sums[c] = planes_a[c].astype(np.int32) @ planes_b_t[c].astype(np.int32).T

    C = np.empty((M, N, 2), dtype=np.uint64)
    for i in range(M):
        for j in range(N):
            total = 0
            qom = 0.0
            for c, m in enumerate(MODULI34):
                r = int(raw_sums[c, i, j]) % m
                q = (r * M34_INVERSES[c]) % m
                total += q * M34_PARTIALS[c]
                qom += q / m
            t = round(qom)
            val = total - t * M34_PROD
            assert -M34_PROD // 2 <= val < M34_PROD // 2
            lo, hi = int_ldexp_f128_exact(val, int(exp_a[i]) + int(exp_b[j]) - 2 * P)
            C[i, j, 0] = lo
            C[i, j, 1] = hi
    return raw_sums, C


def print_glsl_constants() -> None:
    def to_6x44(x: int) -> list[int]:
        limbs = []
        for _ in range(6):
            limbs.append(x & ((1 << 44) - 1))
            x >>= 44
        assert x == 0
        return limbs

    # Verify max signed int64 limb sums
    max_limbs = [0] * 6
    for c, m in enumerate(MODULI34):
        ls = to_6x44(M34_PARTIALS[c])
        for l in range(6):
            max_limbs[l] += (m - 1) * ls[l]
    assert max(max_limbs) < (1 << 62), f"Limb overflow risk: {max(max_limbs)}"
    print(f"// M34_PROD bits={M34_PROD.bit_length()} log2={math.log2(M34_PROD):.4f} max_limb_sum={max(max_limbs):.3e} (< 2^62)")

    p0, p1, p2, p3 = [], [], [], []
    for m in MODULI34:
        p = [pow(256, k, m) for k in range(15)]
        p0.append(p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24))
        p1.append(p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24))
        p2.append(p[8] | (p[9] << 8) | (p[10] << 16) | (p[11] << 24))
        p3.append(p[12] | (p[13] << 8) | (p[14] << 16))
    print("POW0 =", [f"0x{x:08x}u" for x in p0])
    print("POW1 =", [f"0x{x:08x}u" for x in p1])
    print("POW2 =", [f"0x{x:08x}u" for x in p2])
    print("POW3 =", [f"0x{x:08x}u" for x in p3])
    print("M34_INV =", list(M34_INVERSES))
    print("M34_LIMBS =", [f"{x}l" for x in to_6x44(M34_PROD)])
    print("MP34_LIMBS:")
    for c in range(NUM_MODULI34):
        ls = ", ".join(f"{x}l" for x in to_6x44(M34_PARTIALS[c]))
        print(f"    int64_t[6]({ls}), // ch {c:2d} m={MODULI34[c]}")


if __name__ == "__main__":
    print_glsl_constants()
    # Self-test single-step subnormal binary128 RNE against Fraction
    for hb, s_sub in [(115, 4), (128, 17), (240, 129)]:
        for delta in (-1, 0, 1):
            w = (1 << hb) + (1 << (s_sub - 1)) + delta
            exp_shift = -16494 - s_sub
            got = int_ldexp_f128_exact(w, exp_shift)
            ref = fraction_to_f128(Fraction(w, 1) * (Fraction(2) ** exp_shift))
            assert got == ref, f"f128 subnormal mismatch: {got} vs {ref}"
    print("FP128 oracle self-test PASS!")
