// Solves linear systems with a symmetric positive definite matrix in up to 1024 bits, for the Python package.
//
// After scaling the diagonal to at most 1, no entry of the matrix or of its Cholesky factor L is larger than 1. So
// all of them can be whole numbers of L limbs with 64 L - 8 bits after the binary point, and products of blocks are
// exact products of whole numbers. The GPU computes these modulo primes below 8192, as many as the result needs.
//
// The factorization is left-looking, with blocks of 64 columns. Every block needs the products of all finished
// columns, so their residues stay on the GPU. The CPU factors only the blocks on the diagonal, and inverts them, so
// that the rows below are a matrix product too.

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
    u64 over = 0;
#pragma GCC unroll 40
    for (int i = 0; i < A; ++i) {
        u64 carry = 0;
#pragma GCC unroll 40
        for (int j = 0; j < B; ++j) {
            const u128 t = u128(a.v[i]) * b.v[j] + sum.v[i + j] + carry;
            sum.v[i + j] = u64(t);
            carry = u64(t >> 64);
        }
        const u128 t = u128(sum.v[i + B]) + carry + over;
        sum.v[i + B] = u64(t);
        over = u64(t >> 64);
    }
    // A negative number was taken as 2^(64 W) too large
    const u64 minus_a = -u64(negative(a)), minus_b = -u64(negative(b));
    u64 borrow = 0;
    for (int j = 0; j < B; ++j) {
        const u128 t = u128(sum.v[A + j]) - (b.v[j] & minus_a) - borrow;
        sum.v[A + j] = u64(t);
        borrow = u64(t >> 64) & 1;
    }
    borrow = 0;
    for (int i = 0; i < A; ++i) {
        const u128 t = u128(sum.v[B + i]) - (a.v[i] & minus_b) - borrow;
        sum.v[B + i] = u64(t);
        borrow = u64(t >> 64) & 1;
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

constexpr int first_bits(int limbs) { return 128 * limbs + 2; }  // for products, with 128 L - 16 bits, and some more
constexpr int all_bits(int limbs) { return 192 * limbs + 12; }   // the same after another product, see Tables

struct Basis { // enough primes below 8192 for numbers with `bits` bits
    int count = 0, width;                // the product M of all primes has `width` digits of 30 bits
    std::vector<uint32_t> prime;
    std::vector<uint32_t> part, inverse; // [prime][digit] of M / prime, and its inverse modulo the prime
    std::vector<uint32_t> modulus;       // [digit] of M

    explicit Basis(int bits) {
        double have = 0;
        for (uint32_t m = 8191; have < bits; m -= 2) {
            bool is_prime = true;
            for (uint32_t q = 3; q * q <= m; q += 2) is_prime = is_prime && m % q != 0;
            if (is_prime) { prime.push_back(m); have += std::log2(m); }
        }
        count = int(prime.size());
        width = int(have / 30) + 2;
        part.resize(size_t(count) * width);
        modulus.assign(width, 0);
        modulus[0] = 1;
        for (u64 p : prime) {
            u64 carry = 0;
            for (uint32_t &d : modulus) { const u64 v = d * p + carry; d = v & 0x3FFFFFFF; carry = v >> 30; }
        }
        for (int c = 0; c < count; ++c) {
            const u64 p = prime[c];
            u64 rest = 0, y = 1;
            for (int w = width - 1; w >= 0; --w) {
                const u64 v = rest << 30 | modulus[w];
                rest = v % p;
                part[size_t(c) * width + w] = uint32_t(v / p);
            }
            u64 r = residue(&part[size_t(c) * width], p);
            for (u64 e = p - 2; e; e >>= 1, r = r * r % p) if (e & 1) y = y * r % p; // r^(p - 2) is the inverse of r
            inverse.push_back(uint32_t(y));
        }
    }

    uint32_t residue(const uint32_t *digits, u64 p) const {
        u64 r = 0;
        for (int w = width - 1; w >= 0; --w) r = (r << 30 | digits[w]) % p;
        return uint32_t(r);
    }

    // 32 bits of a number made of digits, from bit `at` on
    uint32_t word(const uint32_t *digits, int at) const {
        u64 v = 0;
        for (int w = at / 30; w < width && w <= at / 30 + 2; ++w) {
            const int shift = 30 * w - at;
            v |= shift < 0 ? u64(digits[w]) >> -shift : shift < 32 ? u64(digits[w]) << shift : 0;
        }
        return uint32_t(v);
    }

    // 64 numbers of 2 L limbs from their residues in[c * stride + e], for prime c and number e (Chinese remainder
    // theorem): the sum of x_c * M / p_c, minus a multiple of M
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

// Residues of 64 numbers below 2^(32 digits - 1): out[c * stride + e] for prime c and number e
template <int L>
void split(const std::vector<uint32_t> &prime, const Int<L> *a, int digits, uint16_t *out, size_t stride) {
    double digit[2 * L][64], sum[64], minus[64];
    for (int e = 0; e < 64; ++e) {
        for (int d = 0; d < digits; ++d) digit[d][e] = double(uint32_t(a[e].v[d / 2] >> (32 * (d % 2))));
        minus[e] = negative(a[e]);
    }
    for (size_t c = 0; c < prime.size(); ++c) {
        const double p = prime[c], inv = 1 / p;
        u64 power = 1;
        for (int e = 0; e < 64; ++e) sum[e] = 0;
        for (int d = 0; d < digits; ++d, power = (power << 32) % prime[c]) {
            const double f = double(power);
            for (int e = 0; e < 64; ++e) sum[e] += f * digit[d][e];
        }
        uint16_t r[64];
        const double wrap = p - double(power);
        for (int e = 0; e < 64; ++e) r[e] = uint16_t(int(remainder_of(sum[e] + minus[e] * wrap, p, inv)));
        std::memcpy(out + c * stride, r, sizeof r);
    }
}

// Constants for shaders/residue_solve.comp, in the order that is described there
std::vector<uint32_t> tables(int limbs, const Basis &first, const Basis &all) {
    std::vector<uint32_t> t = all.prime;
    const auto power = [](int e, u64 p) { u64 r = 1; while (e--) r = 2 * r % p; return uint32_t(r); };
    t.insert(t.end(), first.inverse.begin(), first.inverse.end());
    t.insert(t.end(), all.inverse.begin(), all.inverse.end());
    for (uint32_t p : all.prime) t.push_back(((1u << 23) + p / 2) / p);
    for (uint32_t p : first.prime) t.push_back(power(64 * limbs - 8, p));
    for (uint32_t p : first.prime) {
        for (int d = 0; d < 2 * limbs; ++d) t.push_back(power(32 * d, p));
        t.push_back(p - power(64 * limbs, p));
    }
    for (int c = first.count; c < all.count; ++c) {
        const uint32_t p = all.prime[c];
        for (int i = 0; i < first.count; ++i) t.push_back(first.residue(&first.part[size_t(i) * first.width], p));
        t.push_back(p - first.residue(first.modulus.data(), p));
    }
    // L[i][j] has 64 L - 8 bits after the binary point, but the sum of products 192 L - 16
    for (int c = 0; c <= all.count; ++c) {
        const uint32_t *digits = c < all.count ? &all.part[size_t(c) * all.width] : all.modulus.data();
        for (int d = -2; d <= 2 * limbs; ++d) t.push_back(all.word(digits, 128 * limbs - 8 + 32 * d));
    }
    return t;
}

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

    // Buffers. Each finished block needs 128 bytes for each of the first primes and row below it.
    const Basis basis(first_bits(L)), all(all_bits(L));
    const size_t P = size_t(basis.count), Q = size_t(all.count);
    const auto block_bytes = [&](i64 rows) { return size_t(rows) * NB * sizeof(Fix) + Q * NB * NB * 2 + 4; };
    BufferDeleter memory{ctx, {}};
    crtblas_residues::Buffers buffers{};
    if (N > NB) {
        const size_t bytes = P * size_t(N) * size_t(N - NB); // sum of 128 P (N - 64 (b + 1)) over all blocks b
        const std::vector<uint32_t> constants = tables(L, basis, all);
        if (bytes / 4 > UINT32_MAX || block_bytes(N - NB) / 4 > UINT32_MAX) return TOO_LARGE;
        buffers.residues = memory.alloc(bytes);
        buffers.tables = memory.alloc(4 * constants.size());
        buffers.sums = memory.alloc(4 * P * size_t(N) * NB);
        buffers.block = memory.alloc(block_bytes(N - NB));
        if (!buffers.residues || !buffers.tables || !buffers.sums || !buffers.block) return TOO_LARGE;
        if (crtblas_buf_upload(ctx, buffers.tables, 0, constants.data(), 4 * constants.size()) != CRTBLAS_OK ||
            !crtblas_residues::prepare(ctx, 2 * L, uint32_t(P), uint32_t(Q), buffers)) {
            return GPU_ERROR;
        }
    }

    // Cholesky factorization. Instead of dividing by an entry d of the diagonal of L, multiply by inverse * 2^exponent.
    std::vector<Fix> inverse(N);
    std::vector<int> exponent(N);
    Status status = OK;
    i64 smallest = 0; // all pivots so far are at least 2^(smallest - 1)
    // An impossible number means that the matrix is not positive definite, unless it can come from rounding errors.
    // These are about 2^-F, but the solution of an ill-conditioned part magnifies them.
    const auto impossible = [&](i64 top) { return top > 20 - F - smallest ? NOT_POSITIVE : MORE_BITS; };
    const auto pivot = [&](i64 i) {
        Fix &d = row(i)[i];
        const i64 top = length(d.v, L) - F;
        if (negative(d)) { status = impossible(top); return; }
        if (top <= -bits) { status = MORE_BITS; return; }
        smallest = std::min(smallest, top);
        // Newton's method for y = 1 / sqrt(m), where m = pivot * 4^s is between 1/4 and 1
        const i64 s = -top / 2;
        const Fix m = shifted_right<L>(d, -2 * s);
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
        inverse[i] = y;
        exponent[i] = int(s);
        d = shifted_right<L>(times(m, y, F), s);
    };
    // Entries from..to - 1 of row i, after the products of all entries before `from` have been subtracted
    const auto finish_row = [&](i64 i, i64 from, i64 to) {
        Fix *r = row(i);
        for (i64 j = from; j < to; ++j) {
            const Fix *other = row(j);
            Int<2 * L> sum{}, product{};
            for (i64 k = from; k < j; ++k) add_product(sum, r[k], other[k]);
            subtract(r[j], shifted_right<L>(sum, F));
            if (i == j) return pivot(i);
            add_product(product, r[j], inverse[j]);
            // Entries above 1 are impossible. Without this check, they could become too large for Fix.
            const i64 top = length(product.v, 2 * L) - 2 * F + exponent[j];
            if (top > 1) {
                const Status failed = impossible(top);
#pragma omp atomic write
                status = failed;
                return;
            }
            r[j] = shifted_right<L>(product, F - exponent[j]);
        }
    };
    // The block on the diagonal that starts at j0, 16 columns at a time. For short numbers, threads do not pay off.
    const auto factor_block = [&](i64 j0) {
        const i64 end = j0 + NB;
        for (i64 from = j0; from < end; from += 16) {
            const i64 to = from + 16;
            for (i64 i = from; i < to && status == OK; ++i) finish_row(i, from, i + 1);
            if (status != OK) return;
#pragma omp parallel for schedule(static) if (L >= 8)
            for (i64 i = to; i < end; ++i) finish_row(i, from, to);
            if (status != OK) return;
#pragma omp parallel for schedule(dynamic, 2) if (L >= 8)
            for (i64 i = to; i < end; ++i) {
                for (i64 j = to; j <= i; ++j) {
                    Int<2 * L> sum{};
                    for (i64 k = from; k < to; ++k) add_product(sum, row(i)[k], row(j)[k]);
                    subtract(row(i)[j], shifted_right<L>(sum, F));
                }
            }
        }
    };
    // The inverse W of the block on the diagonal, by forward substitution. The numbers have 96 L bits after the binary
    // point, which leaves room for the largest inverse that `bits` allows, and for its rounding errors. Rounded to
    // 64 L of these bits, W still gives a solution with errors of about 2^-F, because no entry of the solution is
    // above 1.
    using Wide = Int<2 * L>;
    constexpr int G = 96 * L;
    std::vector<Wide> W(NB * NB); // [column][row]
    const auto invert = [&](i64 j0) {
        Wide reciprocal[NB];
#pragma omp parallel
        {
#pragma omp for schedule(static)
            for (i64 i = 0; i < NB; ++i) {
                const Fix &d = row(j0 + i)[j0 + i];
                Wide y = shifted_right<2 * L>(inverse[j0 + i], F - G - exponent[j0 + i]);
                for (int step = 0; step < 2; ++step) { // Newton's method for 1 / d
                    Int<3 * L> product{};
                    add_product(product, y, d);
                    Wide rest = shifted_right<2 * L>(product, F);
                    Wide unit{};
                    unit.v[G / 64] = u64(1) << (G % 64);
                    subtract(rest, unit);
                    Int<4 * L> change{};
                    add_product(change, y, rest);
                    subtract(y, shifted_right<2 * L>(change, G));
                }
                reciprocal[i] = y;
            }
#pragma omp for schedule(dynamic)
            for (i64 c = 0; c < NB; ++c) {
                Wide *w = &W[c * NB];
                for (i64 i = 0; i < c; ++i) w[i] = Wide{};
                w[c] = reciprocal[c];
                for (i64 i = c + 1; i < NB; ++i) {
                    Int<3 * L> sum{};
                    for (i64 k = c; k < i; ++k) add_product(sum, w[k], row(j0 + i)[j0 + k]);
                    Wide minus{};
                    subtract(minus, shifted_right<2 * L>(sum, F));
                    Int<4 * L> product{};
                    add_product(product, minus, reciprocal[i]);
                    if (length(product.v, 4 * L) > 2 * G + 32 * L - 2) {
#pragma omp atomic write
                        status = MORE_BITS;
                        break;
                    }
                    w[i] = shifted_right<2 * L>(product, G);
                }
            }
        }
    };
    for (i64 j0 = 0; j0 < N; j0 += NB) {
        const i64 below = j0 + NB, rows = N - below;
        const uint32_t J = uint32_t(j0 / NB);
        if (j0) {
            const uint32_t *sums = crtblas_residues::products(ctx, buffers, uint32_t(N), J, uint32_t(P));
            if (!sums) return GPU_ERROR;
#pragma omp parallel for schedule(static)
            for (i64 i = 0; i < NB; ++i) {
                Int<2 * L> joined[NB];
                basis.join<L>(sums + i * NB, NB * NB, joined);
                for (i64 j = 0; j <= i; ++j) subtract(row(j0 + i)[j0 + j], shifted_right<L>(joined[j], F));
            }
        }
        factor_block(j0);
        if (status != OK) return status;
        if (rows == 0) break;
        invert(j0);
        if (status != OK) return status;

        // The GPU computes all rows below
        const size_t result_bytes = size_t(rows) * NB * sizeof(Fix), bytes = block_bytes(rows);
        auto *staging = static_cast<char *>(crtblas_residues::staging(ctx, bytes));
        if (!staging) return OUT_OF_MEMORY;
        auto *w = reinterpret_cast<uint16_t *>(staging + result_bytes);
        std::memset(staging + bytes - 4, 0, 4);
#pragma omp parallel
        {
#pragma omp for schedule(static)
            for (i64 i = 0; i < NB; ++i) {
                Wide rounded[NB];
                i64 longest = 0;
                for (i64 k = 0; k < NB; ++k) {
                    rounded[k] = shifted_right<2 * L>(W[k * NB + i], G - 64 * L);
                    longest = std::max(longest, length(rounded[k].v, 2 * L));
                }
                split<2 * L>(all.prime, rounded, int(longest / 32 + 1), w + i * NB, NB * NB);
            }
#pragma omp for schedule(static)
            for (i64 i = 0; i < rows; ++i) {
                std::memcpy(staging + size_t(i) * NB * sizeof(Fix), row(below + i) + j0, NB * sizeof(Fix));
            }
        }
        const auto *result = static_cast<const char *>(
            crtblas_residues::finish(ctx, buffers, uint32_t(N), J, uint32_t(P), bytes, result_bytes));
        if (!result) return GPU_ERROR;
        uint32_t top;
        std::memcpy(&top, result + result_bytes, 4);
        if (top) return impossible(top);
#pragma omp parallel for schedule(static)
        for (i64 i = 0; i < rows; ++i) {
            std::memcpy(row(below + i) + j0, result + size_t(i) * NB * sizeof(Fix), NB * sizeof(Fix));
        }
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

    // Forward and back substitution, also in blocks. This takes the unknowns from..to out of the equations
    // i..i + count. factor_of(i, k) points to the factor of unknown k in equation i.
    constexpr i64 GROUP = 16;
    using Sum = Int<3 * L + 1>;
    const auto eliminate = [&](i64 i, i64 count, i64 from, i64 to, const auto &factor_of) {
        for (i64 c = 0; c < nrhs; ++c) {
            Sum sum[GROUP] = {};
            for (i64 k = from; k < to; ++k) {
                for (i64 e = 0; e < count; ++e) add_product(sum[e], x[k * nrhs + c], *factor_of(i + e, k));
            }
            for (i64 e = 0; e < count; ++e) subtract(x[(i + e) * nrhs + c], shifted_right<2 * L + 1>(sum[e], F));
        }
    };
    const auto divide = [&](i64 i) {
        for (i64 c = 0; c < nrhs; ++c) {
            Sum product{};
            add_product(product, x[i * nrhs + c], inverse[i]);
            x[i * nrhs + c] = shifted_right<2 * L + 1>(product, F - exponent[i]);
        }
    };
    const auto lower = [&](i64 i, i64 k) { return row(i) + k; };
    const auto upper = [&](i64 i, i64 k) { return row(k) + i; };
    for (i64 j0 = 0; j0 < N; j0 += NB) {
        for (i64 i = j0; i < j0 + NB; ++i) { eliminate(i, 1, j0, i, lower); divide(i); }
#pragma omp parallel for schedule(static)
        for (i64 i = j0 + NB; i < N; ++i) eliminate(i, 1, j0, j0 + NB, lower);
    }
    for (i64 j0 = N - NB; j0 >= 0; j0 -= NB) {
        for (i64 i = j0 + NB - 1; i >= j0; --i) { eliminate(i, 1, i + 1, j0 + NB, upper); divide(i); }
#pragma omp parallel for schedule(static)
        for (i64 i = 0; i < j0; i += GROUP) eliminate(i, GROUP, j0, j0 + NB, upper);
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
