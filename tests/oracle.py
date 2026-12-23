#!/usr/bin/env python3
"""Independent CPU reference & exact-rational oracle for crtblas (Ozaki Scheme II).

Implements the exact 16-modulus CRT contract (moduli <= 256, product > 2^125.19)
with pure bit-level scaling (no ldexp overflow) and exact single-step IEEE-754
round-to-nearest-even (no subnormal double rounding).
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction
import numpy as np

# 16 pairwise coprime moduli <= 256.
# Product M = 48573661604738456689050873890285909760 (log2(M) = 125.1915...)
MODULI: tuple[int, ...] = (
    256, 255, 253, 251, 247, 241, 239, 233,
    229, 227, 223, 211, 199, 197, 193, 191,
)
NUM_MODULI = len(MODULI)


def verify_moduli() -> int:
    for i in range(NUM_MODULI):
        for j in range(i + 1, NUM_MODULI):
            assert math.gcd(MODULI[i], MODULI[j]) == 1
    M = 1
    for m in MODULI:
        M *= m
    return M


M_PROD = verify_moduli()
M_PARTIALS = tuple(M_PROD // m for m in MODULI)
M_INVERSES = tuple(pow(M_PARTIALS[i] % MODULI[i], -1, MODULI[i]) for i in range(NUM_MODULI))


def choose_scale_bits(K: int) -> int:
    """Choose integer magnitude bits P matching crtblas.cpp exactly."""
    if K <= 1:
        return 56
    max_bits = int(math.floor((123.0 - math.log2(float(K))) * 0.5))
    return min(56, max(48, max_bits))


def compute_row_exponents(A: np.ndarray) -> np.ndarray:
    """For each row of A (M, K), return exact frexp exponent e (handles all normals & subnormals)."""
    M, K = A.shape
    exps = np.zeros(M, dtype=np.int32)
    bits = np.ascontiguousarray(A, dtype=np.float64).view(np.uint64)
    for r in range(M):
        best = None
        for k in range(K):
            u = int(bits[r, k]) & 0x7FFFFFFFFFFFFFFF
            if u == 0:
                continue
            be = (u >> 52) & 0x7FF
            if be != 0:
                e = be - 1022
            else:
                e = (u.bit_length() - 1) - 1073
            if best is None or e > best:
                best = e
        exps[r] = 0 if best is None else best
    return exps


def encode_signed_centered(mag_u64: np.ndarray, sign_neg: np.ndarray, mod: int) -> np.ndarray:
    """Compute signed residue in [-ceil(mod/2), floor((mod-1)/2)] fitting in int8."""
    if mod == 256:
        val = (mag_u64 & np.uint64(0xFF)).astype(np.int32)
        val = np.where(sign_neg, (-val) & 0xFF, val)
        val = np.where(val >= 128, val - 256, val)
        return val.astype(np.int8)
    r = (mag_u64 % np.uint64(mod)).astype(np.int32)
    r = np.where(sign_neg & (r != 0), mod - r, r)
    half = mod // 2
    r = np.where(r > half, r - mod, r)
    return r.astype(np.int8)


def split_matrix_rows(A: np.ndarray, P: int) -> tuple[np.ndarray, np.ndarray]:
    """Scale each row by 2^(P - exp) via exact bit-shifts (no ldexp overflow) and encode 16 int8 planes."""
    M, K = A.shape
    exps = compute_row_exponents(A)
    bits = np.ascontiguousarray(A, dtype=np.float64).view(np.uint64)
    sign_neg = (bits >> np.uint64(63)) != 0
    mag = np.zeros((M, K), dtype=np.uint64)

    for r in range(M):
        row_exp = int(exps[r])
        for k in range(K):
            u = int(bits[r, k]) & 0x7FFFFFFFFFFFFFFF
            if u == 0:
                continue
            be = (u >> 52) & 0x7FF
            if be != 0:
                m53 = (1 << 52) | (u & ((1 << 52) - 1))
                shift = be - 1075 + P - row_exp
            else:
                m53 = u
                shift = -1074 + P - row_exp
            if shift >= 0:
                mag[r, k] = m53 << shift
            elif shift > -53:
                mag[r, k] = m53 >> (-shift)

    planes = np.empty((NUM_MODULI, M, K), dtype=np.int8)
    for c, m in enumerate(MODULI):
        planes[c] = encode_signed_centered(mag, sign_neg, m)
    return exps, planes


def int_ldexp_exact(val: int, exp_shift: int) -> float:
    """Convert exact integer val * 2^exp_shift to IEEE-754 float64 with single-step RNE (no double rounding)."""
    if val == 0:
        return 0.0
    neg = val < 0
    w = -val if neg else val
    hb = w.bit_length() - 1
    be_raw = hb + exp_shift + 1023
    sign_bit = (1 << 63) if neg else 0

    def rshift_rne(x: int, s: int) -> int:
        q = x >> s
        rem = x & ((1 << s) - 1)
        half = 1 << (s - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        return q

    if be_raw <= 0:
        s_sub = -1074 - exp_shift
        if s_sub <= 0:
            sub = w << (-s_sub)
        else:
            sub = rshift_rne(w, s_sub)
        return struct.unpack("<d", struct.pack("<Q", sign_bit | sub))[0]

    if hb <= 52:
        sig = w << (52 - hb)
    else:
        sig = rshift_rne(w, hb - 52)
        if sig == (1 << 53):
            sig >>= 1
            be_raw += 1

    if be_raw >= 2047:
        return struct.unpack("<d", struct.pack("<Q", sign_bit | (0x7FF << 52)))[0]

    frac = sig & ((1 << 52) - 1)
    return struct.unpack("<d", struct.pack("<Q", sign_bit | (be_raw << 52) | frac))[0]


def crt_reconstruct_scalar(residues: list[int], exp_shift: int) -> float:
    """Exact arbitrary-precision CRT reconstruction + single-step IEEE RNE."""
    total = 0
    q_over_m = 0.0
    for c, m in enumerate(MODULI):
        r = residues[c] % m
        q = (r * M_INVERSES[c]) % m
        total += q * M_PARTIALS[c]
        q_over_m += q / m
    t = round(q_over_m)
    val = total - t * M_PROD
    assert -M_PROD // 2 <= val < M_PROD // 2, f"CRT wrap: {val}"
    return int_ldexp_exact(val, exp_shift)


def cpu_ozaki_dgemm(A: np.ndarray, B: np.ndarray, P: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Full CPU reference Ozaki-II DGEMM returning (raw_i32_sums[16, M, N], C_f64[M, N])."""
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    if P is None:
        P = choose_scale_bits(K)
    exp_a, planes_a = split_matrix_rows(A, P)
    exp_b, planes_b_t = split_matrix_rows(B.T, P)

    raw_sums = np.empty((NUM_MODULI, M, N), dtype=np.int32)
    for c in range(NUM_MODULI):
        raw_sums[c] = planes_a[c].astype(np.int32) @ planes_b_t[c].astype(np.int32).T

    C = np.empty((M, N), dtype=np.float64)
    for i in range(M):
        for j in range(N):
            shift = int(exp_a[i]) + int(exp_b[j]) - 2 * P
            C[i, j] = crt_reconstruct_scalar([int(raw_sums[c, i, j]) for c in range(NUM_MODULI)], shift)
    return raw_sums, C


def rational_dot_error(A: np.ndarray, B: np.ndarray, C: np.ndarray, samples: list[tuple[int, int]]) -> dict:
    """Compute exact rational dot products at sampled (i, j) pairs and report normalized error in units of 2^-53."""
    max_ulp_norm = 0.0
    worst = None
    for i, j in samples:
        exact = sum(Fraction(float(A[i, k])) * Fraction(float(B[k, j])) for k in range(A.shape[1]))
        abs_sum = sum(abs(Fraction(float(A[i, k])) * Fraction(float(B[k, j]))) for k in range(A.shape[1]))
        err = abs(Fraction(float(C[i, j])) - exact)
        if abs_sum == 0:
            norm = 0.0 if err == 0 else float("inf")
        else:
            norm = float(err / abs_sum) * (2.0 ** 53)
        if norm > max_ulp_norm:
            max_ulp_norm = norm
            worst = (i, j, norm)
    return {"max_norm_err_2m53": max_ulp_norm, "worst": worst}


def make_test_matrices(M: int, N: int, K: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate challenging test inputs: normal random, varied row/col scales, and exact cancellations."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    row_exp = rng.integers(-15, 16, size=M)
    col_exp = rng.integers(-15, 16, size=N)
    A *= np.ldexp(np.ones(M), row_exp)[:, None]
    B *= np.ldexp(np.ones(N), col_exp)[None, :]
    if M >= 2 and N >= 2 and K >= 4 and K % 2 == 0:
        half = K // 2
        A[0, half:] = -A[0, :half]
        B[half:, 0] = B[:half, 0]
        A[1, :] = 0.0
    return np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(B, dtype=np.float64)


if __name__ == "__main__":
    # Quick self-test of single-step subnormal RNE against Fraction
    for hb, s_sub in [(55, 4), (64, 13), (120, 69)]:
        for delta in (-1, 0, 1):
            w = (1 << hb) + (1 << (s_sub - 1)) + delta
            exp_shift = -1074 - s_sub
            got = int_ldexp_exact(w, exp_shift)
            ref = float(Fraction(w, 1) * (Fraction(2) ** exp_shift))
            assert struct.pack("<d", got) == struct.pack("<d", ref), f"Subnormal mismatch: {got!r} vs {ref!r}"
    print("Oracle subnormal exactness self-test PASS!")
