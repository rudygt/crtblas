#!/usr/bin/env python3
"""Independent CPU reference & exact-rational oracle for crtblas (Ozaki Scheme II).

Implements the exact 16-modulus CRT contract (moduli <= 256, product > 2^124.8)
with 7 x 19-bit limb reconstruction and compares against exact rational
(fractions.Fraction) dot products.
"""

from __future__ import annotations

import math
from fractions import Fraction
import numpy as np

# 16 pairwise coprime moduli <= 256.
# Product M = 256 * 255 * 253 * 251 * 247 * 241 * 239 * 233 * 229 * 227 * 223 * 211 * 199 * 197 * 193 * 191
# log2(M) = 124.805...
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
    """Choose integer magnitude bits P so K * 2^(2P) < M / 4."""
    # log2(M/4) ~ 122.805
    if K <= 1:
        return 56
    max_bits = int(math.floor((math.log2(M_PROD) - 2.2 - math.log2(K)) / 2.0))
    return min(56, max(48, max_bits))


def compute_row_exponents(A: np.ndarray) -> np.ndarray:
    """For each row of A (M, K), return e such that max(|row|) in [2^(e-1), 2^e), or 0 if all zero."""
    max_abs = np.max(np.abs(A), axis=1)
    exps = np.zeros(A.shape[0], dtype=np.int32)
    nz = max_abs > 0.0
    _, e = np.frexp(max_abs[nz])
    exps[nz] = e.astype(np.int32)
    return exps


def encode_signed_centered(mag_u64: np.ndarray, sign_neg: np.ndarray, mod: int) -> np.ndarray:
    """Compute signed residue in [-ceil(mod/2), floor((mod-1)/2)] fitting in int8.

    For mod=256: maps to [-128, 127] (two's complement int8).
    For odd mod<=255: maps to [-(mod-1)//2, (mod-1)//2].
    """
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
    """Scale each row by 2^(P - exp) (truncating toward zero) and encode into 16 int8 residue planes."""
    M, K = A.shape
    exps = compute_row_exponents(A)
    # Shift by (P - exp) using ldexp; values satisfy |scaled| < 2^P <= 2^56
    scales = np.ldexp(np.ones(M, dtype=np.float64), P - exps)
    scaled = A * scales[:, None]
    sign_neg = scaled < 0.0
    mag = np.floor(np.abs(scaled)).astype(np.uint64)
    planes = np.empty((NUM_MODULI, M, K), dtype=np.int8)
    for c, m in enumerate(MODULI):
        planes[c] = encode_signed_centered(mag, sign_neg, m)
    return exps, planes


def crt_reconstruct_scalar(residues: list[int], exp_shift: int) -> float:
    """Exact arbitrary-precision CRT reconstruction + IEEE round-to-nearest-even."""
    total = 0
    q_over_m = 0.0
    for c, m in enumerate(MODULI):
        r = residues[c] % m
        q = (r * M_INVERSES[c]) % m
        total += q * M_PARTIALS[c]
        q_over_m += q / m
    t = round(q_over_m)
    val = total - t * M_PROD
    # Verify val is in (-M/2, M/2)
    assert -M_PROD // 2 <= val < M_PROD // 2, f"CRT wrap: {val}"
    if val == 0:
        return 0.0
    # Python float(int) does exact IEEE-754 round-to-nearest-even for arbitrary ints
    # Scale by 2^exp_shift using math.ldexp (exact for normal numbers)
    return math.ldexp(float(val), exp_shift)


def cpu_ozaki_dgemm(A: np.ndarray, B: np.ndarray, P: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Full CPU reference Ozaki-II DGEMM returning (raw_i32_sums[16, M, N], C_f64[M, N])."""
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    if P is None:
        P = choose_scale_bits(K)
    exp_a, planes_a = split_matrix_rows(A, P)
    exp_b, planes_b_t = split_matrix_rows(B.T, P)  # B^T has shape (N, K)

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
    # Vary row/column scales across ~10 orders of magnitude (while keeping per-row spread reasonable)
    row_exp = rng.integers(-15, 16, size=M)
    col_exp = rng.integers(-15, 16, size=N)
    A *= np.ldexp(np.ones(M), row_exp)[:, None]
    B *= np.ldexp(np.ones(N), col_exp)[None, :]
    # Inject exact cancellation row/col pairs when dimensions allow
    if M >= 2 and N >= 2 and K >= 4 and K % 2 == 0:
        half = K // 2
        A[0, half:] = -A[0, :half]
        B[half:, 0] = B[:half, 0]  # Exact dot product A[0,:] . B[:,0] == 0.0
        # Also test exact zero row/col
        A[1, :] = 0.0
    return np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(B, dtype=np.float64)


def print_crt_constants_glsl() -> None:
    """Print exact 7x19-bit limb constants for GLSL reconstruct.comp."""
    def to_7x19(x: int) -> list[int]:
        limbs = []
        for _ in range(7):
            limbs.append(x & ((1 << 19) - 1))
            x >>= 19
        assert x == 0
        return limbs

    print(f"// M_PROD = {M_PROD} (bits={M_PROD.bit_length()})")
    print("// M_LIMBS:", to_7x19(M_PROD))
    print("// M_INVERSES:", list(M_INVERSES))
    for i in range(NUM_MODULI):
        print(f"// ch {i:2d} (m={MODULI[i]:3d}, inv={M_INVERSES[i]:3d}): {to_7x19(M_PARTIALS[i])}")


if __name__ == "__main__":
    print_crt_constants_glsl()
    A, B = make_test_matrices(32, 32, 256)
    _, C_oz = cpu_ozaki_dgemm(A, B)
    C_ref = A @ B
    samples = [(0, 0), (1, 0), (0, 1)] + [(i, j) for i in range(2, 10) for j in range(2, 10)]
    e_oz = rational_dot_error(A, B, C_oz, samples)
    e_np = rational_dot_error(A, B, C_ref, samples)
    print(f"Exact cancel C_oz[0,0]={C_oz[0,0]}, zero row C_oz[1,0]={C_oz[1,0]}")
    print(f"Rational norm err (2^-53): Ozaki={e_oz['max_norm_err_2m53']:.4f}, NumPy={e_np['max_norm_err_2m53']:.4f}")
