// The two checks of crtblas_set_verify. Both set or lead to CRTBLAS_FLAG_CORRUPTED.
//
// 1. The fast check, which the full one includes. The reconstruction finds the whole number X from its remainders
// as a fraction of the product M of all moduli. |X| is at most K 2^(2P), a small part of M. A wrong remainder
// for the modulus m moves X by a multiple of M / m, and so mostly out of this range. That needs no further data,
// but it misses wrong sums that lead to another possible X.

void check_size(double q_over_m, float limit) {
    if (abs(q_over_m - round(q_over_m)) > double(limit)) atomicOr(flags[0], 16u);
}

// 2. The full check: Freivalds' check of the INT8 products S = A B^T of all channels c, on the raw INT32 sums. With random numbers
// w, x and y, it compares
//     sum w[c] x[m] y[n] S[c, m, n]   with   sum over c and k of w[c] (sum x[m] A[c, m, k]) (sum y[n] B[c, n, k])
// modulo 2^64. All of these are whole numbers, so any difference is an error of the GPU, its memory or its driver.
// reconstruct.comp and reconstruct_f128.comp compute the left side from the same sums as the result, and
// verify.comp the right side. Both go into flags[2] (low half) and flags[3], and crtblas.cpp compares.
//
// Wrong sums pass with a probability below 2^-25, whichever and however many they are. Take one that is off
// by d. |d| < 2^32, so 2^32 does not divide d. Consider the weights w, x and y of this sum one after another, for
// given other weights. Each is one of 2^31 numbers, and makes the difference divisible by g more factors of 2 with
// a probability of at most 2^-g (or 2^-31 for g > 31). To pass, the three need 33 factors together.

uint pcg(uint x) {
    x = x * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

// The random numbers from 0 to 2^31 - 1: w[c] is number c, y[n] number 64 + n and x[m] number 64 + N + m.
int random(uint seed, uint i) { return int(pcg(seed + i) >> 1u); }

int64_t wide(int a, int b) { return int64_t(a) * int64_t(b); } // one instruction on most GPUs

// Each work group calls this once and also adds 1, so work that did not run is found, too.
void add_to_total(int64_t sum) {
    uvec2 x = unpackUint2x32(uint64_t(sum + 1l));
    uint old = atomicAdd(flags[2], x.x);
    atomicAdd(flags[3], x.y + (old + x.x < old ? 1u : 0u));
}
