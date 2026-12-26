// Solves linear systems with a symmetric positive definite matrix in up to 1024 bits, for the Python package.
//
// After scaling the diagonal to at most 1, no entry of the matrix or of its Cholesky factor L is larger than 1. So
// all of them can be whole numbers of L limbs with 64 L - 8 bits after the binary point, and products of blocks are
// exact products of whole numbers. The GPU computes these modulo primes below 8192, as many as the result needs.
//
// The factorization is left-looking, with blocks of 64 columns. Every block needs the products of all finished
// columns, so their residues stay on the GPU, and the CPU converts every entry only once in each direction.

#include "residues.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

namespace {

using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

constexpr int64_t NB = 64;

enum Status { OK = 0, NOT_POSITIVE = 1, MORE_BITS = 2, TOO_LARGE = 3, GPU_ERROR = 4, OUT_OF_MEMORY = 5 };

// --- Whole numbers of W limbs in two's complement, lowest limb first ---

template <int W>
struct Int {
    u64 v[W];
};

template <int W>
bool negative(const Int<W> &a) {
    return a.v[W - 1] >> 63;
}

template <int A, int B>
void add_product(Int<A + B> &sum, const Int<A> &a, const Int<B> &b) {
    u64 z[A + B] = {};
    for (int i = 0; i < A; ++i) {
        u64 carry = 0;
        for (int j = 0; j < B; ++j) {
            const u128 t = u128(a.v[i]) * b.v[j] + z[i + j] + carry;
            z[i + j] = u64(t);
            carry = u64(t >> 64);
        }
        z[i + B] = carry;
    }
    // A negative number was taken as 2^(64 W) too large
    const u64 minus_a = -u64(negative(a)), minus_b = -u64(negative(b));
    i128 t = 0;
    for (int j = 0; j < B; ++j) { t += i128(z[A + j]) - (b.v[j] & minus_a); z[A + j] = u64(t); t >>= 64; }
    t = 0;
    for (int i = 0; i < A; ++i) { t += i128(z[B + i]) - (a.v[i] & minus_b); z[B + i] = u64(t); t >>= 64; }
    u64 carry = 0;
    for (int i = 0; i < A + B; ++i) {
        const u128 s = u128(sum.v[i]) + z[i] + carry;
        sum.v[i] = u64(s);
        carry = u64(s >> 64);
    }
}

// 64 bits of a number with `words` limbs, from bit `at` on. It continues with zeros below, and with its sign above.
u64 bits_at(const u64 *a, i64 words, i64 at) {
    const auto limb = [&](i64 i) { return i < 0 ? 0 : i < words ? a[i] : -(a[words - 1] >> 63); };
    const i64 i = at >> 6;
    const int shift = int(at & 63);
    return shift ? limb(i) >> shift | limb(i + 1) << (64 - shift) : limb(i);
}

template <int R, int W>
Int<R> shifted_right(const Int<W> &a, i64 by) {
    Int<R> r;
    for (int i = 0; i < R; ++i) r.v[i] = bits_at(a.v, W, 64 * i + by);
    return r;
}

template <int W>
void subtract(Int<W> &a, const Int<W> &b) {
    i128 t = 0;
    for (int i = 0; i < W; ++i) { t += i128(a.v[i]) - b.v[i]; a.v[i] = u64(t); t >>= 64; }
}

// Number of bits without the sign: 2^(n - 1) <= a < 2^n for a positive number, and 0 for zero
i64 length(const u64 *a, i64 words) {
    const u64 sign = -(a[words - 1] >> 63);
    for (i64 i = words - 1; i >= 0; --i) if (a[i] != sign) return 64 * i + 64 - __builtin_clzll(a[i] ^ sign);
    return sign ? 1 : 0;
}

// --- Residues modulo primes, in FP64 ---

// v mod p for whole numbers 0 <= v < 2^53. Adding `round` and subtracting it again rounds to a whole number.
inline double remainder_of(double v, double p, double inverse) {
    const double round = 6755399441055744.0; // 1.5 * 2^52
    const double r = v - ((v * inverse + round) - round) * p;
    return r < 0 ? r + p : r;
}

struct Primes {
    int limbs, count = 0, width; // for numbers of `limbs` limbs. Their products have `width` digits of 30 bits.
    std::vector<uint32_t> prime;
    std::vector<double> power;           // [prime][d]: 2^(32 d) mod prime
    std::vector<double> wrap;            // [prime]: -2^(64 limbs) mod prime
    std::vector<double> part, inverse;   // [prime][digit] of M / prime, and its inverse mod prime. M: product of all primes
    std::vector<u64> modulus;            // [digit] of M

    explicit Primes(int limbs_) : limbs(limbs_) {
        double bits = 0;
        for (uint32_t m = 8191; bits < 128 * limbs - 12; m -= 2) { // products are below 2^(128 limbs - 15)
            bool is_prime = true;
            for (uint32_t q = 3; q * q <= m; q += 2) is_prime = is_prime && m % q != 0;
            if (is_prime) { prime.push_back(m); bits += std::log2(m); }
        }
        count = int(prime.size());
        width = int(bits / 30) + 2;
        power.resize(size_t(count) * 2 * limbs);
        part.resize(size_t(count) * width);
        modulus.assign(width, 0);
        modulus[0] = 1;
        for (u64 p : prime) {
            u64 carry = 0;
            for (u64 &d : modulus) { const u64 v = d * p + carry; d = v & 0x3FFFFFFF; carry = v >> 30; }
        }
        for (int c = 0; c < count; ++c) {
            const u64 p = prime[c];
            u64 r = 1;
            for (int d = 0; d < 2 * limbs; ++d, r = (r << 32) % p) power[size_t(c) * 2 * limbs + d] = double(r);
            wrap.push_back(double(p - r));
            u64 rest = 0, y = 1;
            r = 0;
            for (int w = width - 1; w >= 0; --w) {
                const u64 v = rest << 30 | modulus[w];
                rest = v % p;
                part[size_t(c) * width + w] = double(v / p);
                r = (r << 30 | v / p) % p;
            }
            for (u64 e = p - 2; e; e >>= 1, r = r * r % p) if (e & 1) y = y * r % p; // r^(p - 2) is the inverse of r
            inverse.push_back(double(y));
        }
    }

    // Residues of 64 numbers: out[c * stride + e] for prime c and number e
    template <int L>
    void split(const Int<L> *a, uint16_t *out, size_t stride) const {
        double digit[2 * L][64], sum[64], minus[64];
        for (int e = 0; e < 64; ++e) {
            for (int d = 0; d < 2 * L; ++d) digit[d][e] = double(uint32_t(a[e].v[d / 2] >> (32 * (d % 2))));
            minus[e] = negative(a[e]);
        }
        for (int c = 0; c < count; ++c) {
            const double p = prime[c], inv = 1 / p;
            for (int e = 0; e < 64; ++e) sum[e] = minus[e] * wrap[c];
            for (int d = 0; d < 2 * L; ++d) {
                const double f = power[size_t(c) * 2 * L + d];
                for (int e = 0; e < 64; ++e) sum[e] += f * digit[d][e];
            }
            uint16_t r[64];
            for (int e = 0; e < 64; ++e) r[e] = uint16_t(int(remainder_of(sum[e], p, inv)));
            std::memcpy(out + size_t(c) * stride, r, sizeof r);
        }
    }

    // The reverse, for 64 products (Chinese remainder theorem): the sum of x_c * M / p_c, minus a multiple of M
    template <int L>
    void join(const uint32_t *in, size_t stride, Int<2 * L> *out) const {
        double x[64], turns[64] = {}, sum[64 * 2 * L / 15 + 4][64] = {};
        for (int c = 0; c < count; ++c) {
            const double p = prime[c], inv = 1 / p, y = inverse[c];
            for (int e = 0; e < 64; ++e) {
                x[e] = remainder_of(double(int(in[size_t(c) * stride + e])) * y, p, inv);
                turns[e] += x[e] * inv;
            }
            for (int w = 0; w < width; ++w) {
                const double f = part[size_t(c) * width + w];
                for (int e = 0; e < 64; ++e) sum[w][e] += f * x[e];
            }
        }
        for (int e = 0; e < 64; ++e) {
            const i64 turn = i64(std::rint(turns[e]));
            i64 carry = 0;
            u64 digits[2 * L + 2] = {};
            for (int w = 0; w < width; ++w) {
                const i64 v = i64(sum[w][e]) - turn * i64(modulus[w]) + carry;
                const u64 d = u64(v) & 0x3FFFFFFF;
                const int at = 30 * w / 64, shift = 30 * w % 64;
                digits[at] |= d << shift;
                if (shift > 34) digits[at + 1] |= d >> (64 - shift);
                carry = v >> 30;
            }
            if (carry < 0) {
                for (int bit = 30 * width; bit < 128 * L; ++bit) digits[bit / 64] |= u64(1) << (bit % 64);
            }
            std::memcpy(out[e].v, digits, sizeof out[e].v);
        }
    }
};

// --- The solver ---

struct Input { // rows x cols numbers m * 2^e, where m has `words` limbs
    i64 cols, words;
    const u64 *mantissa;
    const i64 *exponent;
    const u64 *m(i64 i, i64 j) const { return mantissa + (i * cols + j) * words; }
    i64 e(i64 i, i64 j) const { return exponent[i * cols + j]; }
    i64 top(i64 i, i64 j) const { return length(m(i, j), words) + e(i, j); } // |number| <= 2^top
    bool zero(i64 i, i64 j) const { return length(m(i, j), words) == 0; }
};

struct BufferDeleter {
    crtblas_ctx_t *ctx;
    std::vector<crtblas_buf_t *> all;
    ~BufferDeleter() { for (crtblas_buf_t *b : all) crtblas_buf_free(ctx, b); }
    crtblas_buf_t *alloc(size_t bytes) {
        crtblas_buf_t *b = crtblas_buf_alloc(ctx, bytes);
        if (b) all.push_back(b);
        return b;
    }
};

template <int L>
Status solve(crtblas_ctx_t *ctx, int bits, i64 n, i64 nrhs, const Input &A, const Input &B, u64 *x_mantissa,
             i64 *x_exponent) {
    using Fix = Int<L>;             // F bits after the binary point
    using Vec = Int<2 * L + 1>;     // 64 L bits after the binary point: entries of x can be as large as 2^bits
    constexpr int F = 64 * L - 8;
    const i64 N = (n + NB - 1) / NB * NB; // with ones on the diagonal in the additional rows
    Fix one{};
    one.v[L - 1] = u64(1) << 56;

    // Powers of two that bring the diagonal to between 1/4 and 1
    std::vector<i64> scale(n);
    for (i64 i = 0; i < n; ++i) {
        if (A.zero(i, i) || A.m(i, i)[A.words - 1] >> 63) return NOT_POSITIVE;
        const i64 top = A.top(i, i);
        scale[i] = -(top >= 0 ? (top + 1) / 2 : -(-top / 2));
    }
    std::vector<Fix> factor(size_t(N) * (N + 1) / 2);
    const auto row = [&](i64 i) { return &factor[size_t(i) * (i + 1) / 2]; };
    bool too_large = false; // an entry outside the diagonal: impossible in a positive definite matrix
#pragma omp parallel for schedule(dynamic, 16) reduction(|| : too_large)
    for (i64 i = 0; i < N; ++i) {
        Fix *r = row(i);
        for (i64 j = 0; j <= i; ++j) {
            if (i >= n) { r[j] = i == j ? one : Fix{}; continue; }
            if (A.zero(i, j)) { r[j] = Fix{}; continue; }
            const i64 shift = A.e(i, j) + scale[i] + scale[j];
            too_large = too_large || A.top(i, j) + scale[i] + scale[j] > 1;
            for (int l = 0; l < L; ++l) r[j].v[l] = bits_at(A.m(i, j), A.words, 64 * l - shift - F);
        }
    }
    if (too_large) return NOT_POSITIVE;

    // Buffers. Each finished block needs 128 bytes for each prime and row below it.
    const Primes primes(L);
    const size_t P = size_t(primes.count);
    const auto offset = [&](i64 b) { return 128 * P * size_t(b * N - NB / 2 * b * (b + 1)); };
    BufferDeleter buffers{ctx, {}};
    crtblas_buf_t *residues = nullptr, *moduli = nullptr, *scratch = nullptr;
    if (N > NB) {
        const size_t bytes = offset(N / NB - 1);
        if (bytes / 4 > UINT32_MAX) return TOO_LARGE;
        residues = buffers.alloc(bytes);
        moduli = buffers.alloc(4 * P);
        scratch = buffers.alloc(P * size_t(N - NB) * NB * 4);
        if (!residues || !moduli || !scratch) return TOO_LARGE;
        if (crtblas_buf_upload(ctx, moduli, 0, primes.prime.data(), 4 * P) != CRTBLAS_OK) return GPU_ERROR;
    }

    // Cholesky factorization. Instead of dividing by an entry d of the diagonal of L, multiply by inverse * 2^exponent.
    std::vector<Fix> inverse(N);
    std::vector<int> exponent(N);
    Status status = OK;
    i64 smallest = 0; // all pivots so far are at least 2^(smallest - 1)
    // An impossible number means that the matrix is not positive definite, unless it can come from rounding errors.
    // These are about 2^-F, but the solution of an ill-conditioned part magnifies them.
    const auto impossible = [&](i64 top) { return top > 20 - F - smallest ? NOT_POSITIVE : MORE_BITS; };
    const auto finish_row = [&](i64 i, i64 j0, i64 end) { // the entries of row i in the block that starts at j0
        Fix *r = row(i) + j0;
        const auto fail = [&](Status s) {
#pragma omp atomic write
            status = s;
        };
        for (i64 j = 0; j < end; ++j) {
            const Fix *other = row(j0 + j) + j0;
            Int<2 * L> sum{};
            for (i64 k = 0; k < j; ++k) add_product(sum, r[k], other[k]);
            subtract(r[j], shifted_right<L>(sum, F));
            if (i > j0 + j) {
                Int<2 * L> product{};
                add_product(product, r[j], inverse[j0 + j]);
                // Entries above 1 are impossible. Without this check, they could become too large for Fix.
                const i64 top = length(product.v, 2 * L) - 2 * F + exponent[j0 + j];
                if (top > 1) return fail(impossible(top));
                r[j] = shifted_right<L>(product, F - exponent[j0 + j]);
                continue;
            }
            const i64 top = length(r[j].v, L) - F;
            if (negative(r[j])) return fail(impossible(top));
            if (top <= -bits) return fail(MORE_BITS);
            smallest = std::min(smallest, top);
            // Newton's method for y = 1 / sqrt(m), where m = pivot * 4^s is between 1/4 and 1
            const i64 s = -top / 2;
            const Fix m = shifted_right<L>(r[j], -2 * s);
            const auto times = [&](const Fix &a, const Fix &b, int shift) {
                Int<2 * L> z{};
                add_product(z, a, b);
                return shifted_right<L>(z, shift);
            };
            Fix y{};
            y.v[L - 1] = u64(std::ldexp(1 / std::sqrt(std::ldexp(double(m.v[L - 1]) + double(m.v[L - 2]) * 0x1p-64, -56)), 56));
            for (int good = 40; good < 2 * F; good *= 2) {
                Fix rest = times(m, times(y, y, F), F), step;
                subtract(rest, one);
                step = times(y, rest, F + 1);
                subtract(y, step);
            }
            inverse[j0 + j] = y;
            exponent[j0 + j] = int(s);
            r[j] = shifted_right<L>(times(m, y, F), s);
        }
    };
    for (i64 j0 = 0; j0 < N; j0 += NB) {
        const i64 rows = N - j0;
        if (j0) {
            const uint32_t *sums = crtblas_residues::products(ctx, residues, moduli, scratch, uint32_t(N), uint32_t(j0 / NB), uint32_t(P));
            if (!sums) return GPU_ERROR;
#pragma omp parallel for schedule(static)
            for (i64 i = 0; i < rows; ++i) {
                Int<2 * L> joined[NB];
                primes.join<L>(sums + i * NB, size_t(rows) * NB, joined);
                for (i64 j = 0; j < std::min(NB, i + 1); ++j) subtract(row(j0 + i)[j0 + j], shifted_right<L>(joined[j], F));
            }
        }
        for (i64 i = 0; i < NB && status == OK; ++i) finish_row(j0 + i, j0, i + 1);
        if (status != OK) return status;
        const i64 below = j0 + NB;
        if (below == N) break;
        const size_t bytes = 128 * P * size_t(N - below);
        auto *staging = static_cast<uint16_t *>(crtblas_residues::staging(ctx, bytes));
        if (!staging) return OUT_OF_MEMORY;
#pragma omp parallel for schedule(static)
        for (i64 i = below; i < N; ++i) {
            finish_row(i, j0, NB);
            primes.split<L>(row(i) + j0, staging + (i - below) * NB, size_t(N - below) * NB);
        }
        if (status != OK) return status;
        if (!crtblas_residues::upload(ctx, residues, offset(j0 / NB), bytes)) return GPU_ERROR;
    }

    // The right-hand sides, scaled like the matrix and to at most 1
    std::vector<i64> unit(nrhs, 0);
    std::vector<Vec> x(size_t(N) * nrhs, Vec{});
    for (i64 c = 0; c < nrhs; ++c) {
        bool any = false;
        for (i64 i = 0; i < n; ++i) {
            if (B.zero(i, c)) continue;
            unit[c] = any ? std::min(unit[c], -B.top(i, c) - scale[i]) : -B.top(i, c) - scale[i];
            any = true;
        }
        for (i64 i = 0; i < n; ++i) {
            if (B.zero(i, c)) continue;
            const i64 shift = B.e(i, c) + scale[i] + unit[c];
            for (int l = 0; l < 2 * L + 1; ++l) x[i * nrhs + c].v[l] = bits_at(B.m(i, c), B.words, 64 * l - shift - 64 * L);
        }
    }

    // Forward and back substitution, also in blocks. entry(i, k) is the factor of unknown k in equation i.
    const auto substitute = [&](i64 i, i64 from, i64 to, bool divide, const auto &entry) {
        for (i64 c = 0; c < nrhs; ++c) {
            Int<3 * L + 1> sum{};
            for (i64 k = from; k < to; ++k) add_product(sum, x[k * nrhs + c], entry(i, k));
            Vec &value = x[i * nrhs + c];
            subtract(value, shifted_right<2 * L + 1>(sum, F));
            if (!divide) continue;
            Int<3 * L + 1> product{};
            add_product(product, value, inverse[i]);
            value = shifted_right<2 * L + 1>(product, F - exponent[i]);
        }
    };
    const auto lower = [&](i64 i, i64 k) -> const Fix & { return row(i)[k]; };
    const auto upper = [&](i64 i, i64 k) -> const Fix & { return row(k)[i]; };
    for (i64 j0 = 0; j0 < N; j0 += NB) {
        for (i64 i = j0; i < j0 + NB; ++i) substitute(i, j0, i, true, lower);
#pragma omp parallel for schedule(static)
        for (i64 i = j0 + NB; i < N; ++i) substitute(i, j0, j0 + NB, false, lower);
    }
    for (i64 j0 = N - NB; j0 >= 0; j0 -= NB) {
        for (i64 i = j0 + NB - 1; i >= j0; --i) substitute(i, i + 1, j0 + NB, true, upper);
#pragma omp parallel for schedule(static)
        for (i64 i = 0; i < j0; ++i) substitute(i, j0, j0 + NB, false, upper);
    }
    for (i64 i = 0; i < n; ++i) {
        for (i64 c = 0; c < nrhs; ++c) {
            std::memcpy(x_mantissa + (i * nrhs + c) * (2 * L + 1), x[i * nrhs + c].v, sizeof(Vec));
            x_exponent[i * nrhs + c] = scale[i] - unit[c] - 64 * L;
        }
    }
    return OK;
}

template <int L = 2>
Status choose(int limbs, crtblas_ctx_t *ctx, int bits, i64 n, i64 nrhs, const Input &A, const Input &B, u64 *x, i64 *e) {
    if constexpr (L <= 17) {
        if (L < limbs) return choose<L + 1>(limbs, ctx, bits, n, nrhs, A, B, x, e);
        return solve<L>(ctx, bits, n, nrhs, A, B, x, e);
    } else {
        return TOO_LARGE;
    }
}

} // namespace

// Limbs of the numbers inside the solver: room for the sign, 7 bits before the binary point, and at least 24 more
// bits than asked for, against rounding errors. The entries of x have 2 * limbs + 1 limbs.
extern "C" int crtblas_spd_limbs(int bits) { return (bits + 32 + 63) / 64; }

// Solves A X = B, where A is n x n, positive definite and given by its lower triangle, and B is n x nrhs. All numbers
// are m * 2^e, where m is a whole number in two's complement with the lowest limb first: a_words limbs for A, b_words
// for B. Matrices are row-major. 64 <= bits <= 1024. Returns a Status.
extern "C" int crtblas_spd_solve(crtblas_ctx_t *ctx, int bits, int64_t n, int64_t nrhs, int64_t a_words,
                                 const uint64_t *a, const int64_t *a_exponent, int64_t b_words, const uint64_t *b,
                                 const int64_t *b_exponent, uint64_t *x, int64_t *x_exponent) {
    try {
        return choose(crtblas_spd_limbs(bits), ctx, bits, n, nrhs, Input{n, a_words, a, a_exponent},
                      Input{nrhs, b_words, b, b_exponent}, x, x_exponent);
    } catch (const std::bad_alloc &) {
        return OUT_OF_MEMORY;
    }
}
