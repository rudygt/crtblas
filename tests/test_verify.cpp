// Tests of crtblas_set_verify: correct products must pass with the same bits as without the check, and wrong
// sums, which the test writes into GPU memory, must be found: always by the full check, and mostly by the fast
// one. Without a check, the same errors must change the result, or the test would prove nothing.

#include "crtblas.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::mt19937_64 rng(20261230);
int failures = 0;

void expect(bool ok, const char *what) {
    if (!ok && ++failures <= 20) std::printf("FAIL: %s\n", what);
}

int64_t below(int64_t n) { return static_cast<int64_t>(rng() % static_cast<uint64_t>(n)); }

std::vector<double> matrix(int64_t size) {
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::vector<double> x(static_cast<size_t>(size));
    for (double &e : x) e = value(rng) * static_cast<double>(1 << below(8));
    return x;
}

std::vector<crtblas_f128_t> quad(const std::vector<double> &x) {
    std::vector<crtblas_f128_t> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __float128 q = static_cast<__float128>(x[i]) / 3;
        std::memcpy(&y[i], &q, 16);
    }
    return y;
}

template <class T> bool same(const std::vector<T> &x, const std::vector<T> &y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
}

const crtblas_verify_t kModes[] = {CRTBLAS_VERIFY_FAST, CRTBLAS_VERIFY_FULL};
const crtblas_f128_t kOne{0, 0x3FFF000000000000ull}, kZero{0, 0};

struct Product {
    int64_t M, N, K;
    std::vector<double> A, B;
    std::vector<crtblas_f128_t> qA, qB;

    Product(int64_t m, int64_t n, int64_t k) : M(m), N(n), K(k), A(matrix(m * k)), B(matrix(k * n)), qA(quad(A)), qB(quad(B)) {}

    crtblas_status_t run(crtblas_ctx_t *ctx, std::vector<double> &C, crtblas_timing_t *t = nullptr) const {
        return crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, 1.0, A.data(), K,
                             B.data(), N, 0.0, C.data(), N, t);
    }
    crtblas_status_t run(crtblas_ctx_t *ctx, std::vector<crtblas_f128_t> &C, crtblas_timing_t *t = nullptr) const {
        return crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, kOne, qA.data(), K,
                             qB.data(), N, kZero, C.data(), N, t);
    }
    std::vector<int32_t> sums(crtblas_ctx_t *ctx, bool is_quad) const {
        std::vector<int32_t> s(static_cast<size_t>((is_quad ? 34 : 16) * M * N));
        std::vector<double> C(static_cast<size_t>(M * N));
        std::vector<crtblas_f128_t> Q(static_cast<size_t>(M * N));
        const crtblas_status_t rc =
            is_quad ? crtblas_qgemm_debug_sums(ctx, M, N, K, qA.data(), qB.data(), s.data(), Q.data(), nullptr)
                    : crtblas_dgemm_debug_sums(ctx, M, N, K, A.data(), B.data(), s.data(), C.data(), nullptr);
        expect(rc == CRTBLAS_OK, "debug sums");
        return s;
    }
};

// Correct products of many shapes, in all accuracy modes
void correct_products(crtblas_ctx_t *ctx) {
    const int64_t sizes[] = {1, 2, 3, 5, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 200, 257};
    int count = 0;
    for (int i = 0; i < 60; ++i) {
        const Product p(sizes[below(16)], sizes[below(16)], sizes[below(16)]);
        const size_t size = static_cast<size_t>(p.M * p.N);
        crtblas_set_accuracy(ctx, static_cast<crtblas_accuracy_t>(i % 2));
        std::vector<double> plain(size), checked(size);
        std::vector<crtblas_f128_t> qplain(size), qchecked(size);
        crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
        expect(p.run(ctx, plain) == CRTBLAS_OK && p.run(ctx, qplain) == CRTBLAS_OK, "product without the check");
        for (const crtblas_verify_t mode : kModes) {
            crtblas_set_verify(ctx, mode);
            crtblas_timing_t t{};
            expect(p.run(ctx, checked, &t) == CRTBLAS_OK && !(t.flags & CRTBLAS_FLAG_CORRUPTED), "correct FP64 product");
            expect(p.run(ctx, qchecked, &t) == CRTBLAS_OK && !(t.flags & CRTBLAS_FLAG_CORRUPTED), "correct FP128 product");
            expect(same(plain, checked) && same(qplain, qchecked), "same bits with the check");
            count += 2;
        }
    }
    // The largest possible results, for the sizes where they come closest to the limit of the fast check
    for (const int64_t K : {1, 2, 3, 1024, 2048, 5792, 8192, 131071}) {
        Product big(3, 2, K);
        const __float128 q = 1 - static_cast<__float128>(0x1p-113);
        crtblas_f128_t largest;
        std::memcpy(&largest, &q, 16);
        for (const double sign : {1.0, -1.0}) {
            big.A.assign(big.A.size(), 0x1.fffffffffffffp-1);
            big.B.assign(big.B.size(), sign * 0x1.fffffffffffffp-1);
            big.qA.assign(big.qA.size(), largest);
            big.qB = big.qA;
            for (crtblas_f128_t &e : big.qB) e.hi ^= sign < 0 ? 1ull << 63 : 0;
            std::vector<double> C(6);
            std::vector<crtblas_f128_t> qC(6);
            crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
            crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
            expect(big.run(ctx, C) == CRTBLAS_OK, "largest FP64 results");
            const bool quad_fits = big.run(ctx, qC) == CRTBLAS_OK; // some drivers refuse the largest K in FP128
            expect(quad_fits || K == 131071, "largest FP128 results");
            for (const crtblas_verify_t mode : kModes) {
                crtblas_set_verify(ctx, mode);
                std::vector<double> D(6);
                std::vector<crtblas_f128_t> qD(6);
                expect(big.run(ctx, D) == CRTBLAS_OK && same(C, D), "largest FP64 results with the check");
                ++count;
                if (!quad_fits) continue;
                expect(big.run(ctx, qD) == CRTBLAS_OK && same(qC, qD), "largest FP128 results with the check");
                ++count;
            }
        }
    }
    std::printf("  %d correct products accepted, with the same bits\n", count);
}

// Flip bits in the sums. `flips` of them are in the same row, and bit < 0 stands for a random bit. `least` is the
// share of the wrong results that the fast check must find.
template <class T>
void wrong_sums(crtblas_ctx_t *ctx, bool is_quad, int trials, int flips, int bit, double least, const char *name) {
    int found = 0, wrong = 0, fast = 0, repeated = 0;
    for (int i = 0; i < trials;) {
        const Product p(1 + below(150), 2 + flips + below(150), 1 + below(150));
        crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
        const std::vector<int32_t> sums = p.sums(ctx, is_quad);
        const int64_t channels = is_quad ? 34 : 16, stride = (p.N + 3) / 4 * 4;
        std::vector<T> right(static_cast<size_t>(p.M * p.N));
        expect(p.run(ctx, right) == CRTBLAS_OK, "correct product");
        for (int j = 0; j < 25 && i < trials; ++j, ++i) {
            const int64_t ch = below(channels), m = below(p.M), n = below(p.N - flips + 1);
            const uint64_t seed = rng();
            std::vector<T> C(right.size());
            auto run = [&](crtblas_verify_t mode) {
                std::mt19937_64 bits(seed);
                for (int f = 0; f < flips; ++f) {
                    const uint32_t flip = 1u << (bit < 0 ? bits() % 32 : static_cast<uint64_t>(bit));
                    const auto old = static_cast<uint32_t>(sums[static_cast<size_t>((ch * p.M + m) * p.N + n + f)]);
                    crtblas_debug_corrupt_sum(ctx, (ch * p.M + m) * stride + n + f, static_cast<int32_t>(old ^ flip));
                }
                std::memset(C.data(), 0x5a, C.size() * sizeof(T));
                const std::vector<T> untouched = C;
                crtblas_set_verify(ctx, mode);
                crtblas_timing_t t{};
                const crtblas_status_t rc = p.run(ctx, C, &t);
                if (rc == CRTBLAS_ERR_CORRUPTED) {
                    expect((t.flags & CRTBLAS_FLAG_CORRUPTED) && same(C, untouched), "C is unchanged after an error");
                    return true;
                }
                expect(rc == CRTBLAS_OK, "status with wrong sums");
                return false;
            };
            found += run(CRTBLAS_VERIFY_FULL);
            repeated += p.run(ctx, C) == CRTBLAS_OK && same(C, right);
            const bool fast_found = run(CRTBLAS_VERIFY_FAST);
            repeated += p.run(ctx, C) == CRTBLAS_OK && same(C, right);
            run(CRTBLAS_VERIFY_OFF);
            if (!same(C, right)) {
                ++wrong;
                fast += fast_found;
            } else { // some bits of a sum do not change its remainder modulo 256
                expect(!fast_found, "the fast check accepts a correct result");
            }
        }
    }
    std::printf("  %-31s full check: %d of %d found; fast check: %d of the %d that gave a wrong result (%.1f %%)\n", name,
                found, trials, fast, wrong, 100.0 * fast / wrong);
    expect(found == trials, "the full check finds every wrong sum");
    expect(repeated == 2 * trials, "the next product is correct");
    expect(wrong > trials * 8 / 10, "the injected errors matter");
    expect(fast >= least * wrong, "the fast check finds most errors");
}

// The other entry points: DSYRK, ZGEMM, buffers on the GPU, and products in blocks
void entry_points(const char *device, crtblas_ctx_t *ctx) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    const int64_t n = 150, k = 90;
    const std::vector<double> A = matrix(n * k), B = matrix(n * k);
    const std::vector<crtblas_f128_t> qA = quad(A);
    const size_t size = static_cast<size_t>(n * n);
    const int32_t wrong = 123456789; // larger than any sum of these products
    auto both = [&](auto call, int64_t index, const char *what) {
        auto corrupt = [&] { // enough elements for the fast check
            for (int i = 0; i < 8; ++i) crtblas_debug_corrupt_sum(ctx, index + i, wrong + 977 * i);
        };
        for (const crtblas_verify_t mode : kModes) {
            crtblas_set_verify(ctx, mode);
            expect(call() == CRTBLAS_OK, what);
            corrupt();
            expect(call() == CRTBLAS_ERR_CORRUPTED, what);
            expect(call() == CRTBLAS_OK, what);
        }
        crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
        corrupt();
        expect(call() == CRTBLAS_OK, what);
    };
    const int64_t stride = 152, below_diagonal = (5 * n + 140) * stride + 3;
    std::vector<double> C(size), D(size);
    auto syrk = [&](std::vector<double> &out) {
        return crtblas_dsyrk(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_LOWER, CRTBLAS_NO_TRANS, n, k, 1.0, A.data(), k, 0.0,
                             out.data(), n, nullptr);
    };
    both([&] { return syrk(C); }, below_diagonal, "DSYRK");
    crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
    syrk(C);
    for (const crtblas_verify_t mode : kModes) {
        crtblas_set_verify(ctx, mode);
        syrk(D);
        expect(same(C, D), "DSYRK gives the same bits with the check");
    }

    std::vector<crtblas_c128_t> zA(static_cast<size_t>(n * k)), zC(size);
    for (size_t i = 0; i < zA.size(); ++i) zA[i] = {A[i], B[i]};
    for (const crtblas_accuracy_t mode : {CRTBLAS_ACCURACY_FAST, CRTBLAS_ACCURACY_STRICT}) {
        crtblas_set_accuracy(ctx, mode);
        std::vector<crtblas_c128_t> simple = zA; // STRICT refuses inputs with too many bits
        for (auto &z : simple) z = {static_cast<float>(z.re), static_cast<float>(z.im)};
        both([&] {
            return crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_CONJ_TRANS, n, n, k, {1.0, 0.0},
                                 simple.data(), k, simple.data(), k, {0.0, 0.0}, zC.data(), n, nullptr);
        }, below_diagonal, "ZGEMM");
    }
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);

    crtblas_buf_t *a = crtblas_buf_alloc(ctx, A.size() * 8), *b = crtblas_buf_alloc(ctx, B.size() * 8);
    crtblas_buf_t *q = crtblas_buf_alloc(ctx, qA.size() * 16), *c = crtblas_buf_alloc(ctx, size * 16);
    crtblas_buf_upload(ctx, a, 0, A.data(), A.size() * 8);
    crtblas_buf_upload(ctx, b, 0, B.data(), B.size() * 8);
    crtblas_buf_upload(ctx, q, 0, qA.data(), qA.size() * 16);
    both([&] {
        return crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, n, n, k, 1.0, a, k, b, k, 0.0,
                                 c, n, nullptr);
    }, below_diagonal, "DGEMM on the GPU");
    both([&] {
        return crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, n, n, k, 1.0, a, k, a, k, 0.0,
                                 c, n, nullptr);
    }, below_diagonal, "A times its transpose on the GPU");
    both([&] {
        return crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, n, n, k, kOne, q, k, q, k,
                                 kZero, c, n, nullptr);
    }, below_diagonal, "QGEMM on the GPU");
    for (crtblas_buf_t *buf : {a, b, q, c}) crtblas_buf_free(ctx, buf);

    // A new context that needs several blocks, and gets the check from the environment
#ifdef _WIN32
    _putenv("CRTBLAS_MAX_BUFFER_MB=1");
    _putenv("CRTBLAS_VERIFY=full");
#else
    setenv("CRTBLAS_MAX_BUFFER_MB", "1", 1);
    setenv("CRTBLAS_VERIFY", "full", 1);
#endif
    crtblas_ctx_t *small = crtblas_create(device);
    expect(small != nullptr, "context with CRTBLAS_VERIFY=full");
    if (small) {
        const Product p(300, 280, 120);
        std::vector<double> plain(300 * 280), blocks(300 * 280);
        crtblas_set_verify(ctx, CRTBLAS_VERIFY_OFF);
        crtblas_set_accuracy(small, CRTBLAS_ACCURACY_FAST);
        expect(p.run(ctx, plain) == CRTBLAS_OK && p.run(small, blocks) == CRTBLAS_OK && same(plain, blocks), "blocks");
        crtblas_debug_corrupt_sum(small, 77, wrong);
        expect(p.run(small, blocks) == CRTBLAS_ERR_CORRUPTED, "wrong sum in the first block");
        expect(p.run(small, blocks) == CRTBLAS_OK && same(plain, blocks), "blocks after an error");
        crtblas_destroy(small);
    }
    std::printf("  DSYRK, ZGEMM, products on the GPU and in blocks checked\n");
}

} // namespace

int main(int argc, char **argv) {
    const char *device = argc > 1 ? argv[1] : nullptr;
    const int trials = argc > 2 ? std::atoi(argv[2]) : 200;
    crtblas_ctx_t *ctx = crtblas_create(device);
    if (!ctx) {
        std::printf("Failed to open device\n");
        return 1;
    }
    std::printf("Check of the products on %s\n", crtblas_device_info(ctx)->name);
    expect(crtblas_set_verify(nullptr, CRTBLAS_VERIFY_FULL) == CRTBLAS_ERR_INVALID_ARG, "no context");
    correct_products(ctx);
    wrong_sums<double>(ctx, false, trials, 1, -1, 0.85, "FP64, one flipped bit:");
    wrong_sums<crtblas_f128_t>(ctx, true, trials, 1, -1, 0.95, "FP128, one flipped bit:");
    wrong_sums<crtblas_f128_t>(ctx, true, trials / 4, 2, -1, 0.95, "FP128, two in one row:");
    wrong_sums<crtblas_f128_t>(ctx, true, trials / 4, 2, 31, 0.95, "FP128, the highest bit of two:");
    entry_points(device, ctx);
    crtblas_destroy(ctx);
    std::printf(failures ? "%d FAILURES\n" : "ALL PASS\n", failures);
    return failures != 0;
}
