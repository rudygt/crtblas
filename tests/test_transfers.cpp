// Tests for the ways to bring host matrices into GPU memory and the result back.
// Large matrices are transferred in pieces, or written directly into GPU memory if the CPU can reach it.
// Both must give the same bits as products of tiles that are small enough for a single transfer.

#include "crtblas.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(cond, ...)                                                \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
            std::exit(1);                                               \
        }                                                               \
    } while (0)

template <typename T> struct Type;
template <> struct Type<double> {
    static constexpr const char *name = "DGEMM";
    static constexpr auto gemm = crtblas_dgemm;
    static double make(double x) { return x; }
};
template <> struct Type<crtblas_f128_t> {
    static constexpr const char *name = "QGEMM";
    static constexpr auto gemm = crtblas_qgemm;
    static crtblas_f128_t make(double x) {
        const __float128 q = static_cast<__float128>(x) / 3; // fill all digits
        crtblas_f128_t r;
        std::memcpy(&r, &q, sizeof(r));
        return r;
    }
};

struct Case {
    int64_t M, N, K, pad; // pad: unused elements at the end of each row
    bool row_major, ta, tb;
    double alpha, beta;
};

template <typename T> static std::vector<T> random_matrix(size_t size, std::mt19937_64 &rng) {
    std::normal_distribution<double> dist;
    std::vector<T> x(size);
    for (T &v : x) v = Type<T>::make(dist(rng));
    return x;
}

template <typename T> static bool same(const std::vector<T> &x, const std::vector<T> &y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
}

template <typename T> static void test_gemm(crtblas_ctx_t *const (&ctxs)[2], const Case &c) {
    std::mt19937_64 rng(7);
    const auto layout = c.row_major ? CRTBLAS_ROW_MAJOR : CRTBLAS_COL_MAJOR;
    const auto ta = c.ta ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS, tb = c.tb ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS;
    const bool a_by_row = c.row_major != c.ta, b_by_row = c.row_major != c.tb;
    const int64_t lda = (a_by_row ? c.K : c.M) + c.pad, ldb = (b_by_row ? c.N : c.K) + c.pad;
    const int64_t ldc = (c.row_major ? c.N : c.M) + c.pad;
    const auto a = random_matrix<T>(lda * (a_by_row ? c.M : c.K), rng);
    const auto b = random_matrix<T>(ldb * (b_by_row ? c.K : c.N), rng);
    const auto c0 = random_matrix<T>(ldc * (c.row_major ? c.M : c.N), rng);
    const T alpha = Type<T>::make(c.alpha), beta = Type<T>::make(c.beta);

    // An element depends only on its own row and column, so tiles give the same bits
    auto expected = c0;
    const int64_t tile = 600;
    for (int64_t i = 0; i < c.M; i += tile) {
        for (int64_t j = 0; j < c.N; j += tile) {
            const auto rc = Type<T>::gemm(ctxs[0], layout, ta, tb, std::min(tile, c.M - i), std::min(tile, c.N - j), c.K,
                                          alpha, a.data() + (a_by_row ? i * lda : i), lda,
                                          b.data() + (b_by_row ? j : j * ldb), ldb, beta,
                                          expected.data() + (c.row_major ? i * ldc + j : j * ldc + i), ldc, nullptr);
            CHECK(rc == CRTBLAS_OK, "%s tile: status %d", Type<T>::name, rc);
        }
    }
    for (int k = 0; k < 2; ++k) {
        auto out = c0;
        const auto rc = Type<T>::gemm(ctxs[k], layout, ta, tb, c.M, c.N, c.K, alpha, a.data(), lda, b.data(), ldb, beta,
                                      out.data(), ldc, nullptr);
        CHECK(rc == CRTBLAS_OK, "%s %s: status %d", Type<T>::name, k ? "in pieces" : "default", rc);
        CHECK(same(out, expected), "%s %s %dx%dx%d: other bits than in tiles", Type<T>::name, k ? "in pieces" : "default",
              (int)c.M, (int)c.N, (int)c.K);
    }
    std::printf("  PASS %s M=%d N=%d K=%d pad=%d %s%s%s alpha=%g beta=%g\n", Type<T>::name, (int)c.M, (int)c.N, (int)c.K,
                (int)c.pad, c.row_major ? "row" : "col", c.ta ? " A^T" : "", c.tb ? " B^T" : "", c.alpha, c.beta);
}

// A refused product must leave all of C as it was, also when its result was already on the way.
template <typename T> static void test_refused(crtblas_ctx_t *const (&ctxs)[2]) {
    const int64_t M = 1100, N = 1000, K = 8;
    std::mt19937_64 rng(8);
    auto a = random_matrix<T>(M * K, rng);
    const auto b = random_matrix<T>(K * N, rng), c0 = random_matrix<T>(M * N, rng);
    const auto good = a;
    a[5] = Type<T>::make(std::numeric_limits<double>::quiet_NaN());
    for (auto *ctx : ctxs) {
        auto out = c0, first = c0;
        auto run = [&](const std::vector<T> &x, std::vector<T> &y) {
            return Type<T>::gemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, Type<T>::make(1),
                                 x.data(), K, b.data(), N, Type<T>::make(0), y.data(), N, nullptr);
        };
        CHECK(run(good, first) == CRTBLAS_OK, "%s before the refused product", Type<T>::name);
        CHECK(run(a, out) == CRTBLAS_ERR_FALLBACK, "%s with a NaN was not refused", Type<T>::name);
        CHECK(same(out, c0), "%s changed C although it refused the product", Type<T>::name);
        CHECK(run(good, out) == CRTBLAS_OK && same(out, first), "%s after the refused product", Type<T>::name);
    }
    std::printf("  PASS %s refused: C unchanged, next product correct\n", Type<T>::name);
}

// The other triangle must stay as it was, and the computed one must match DGEMM.
static void test_syrk(crtblas_ctx_t *const (&ctxs)[2], crtblas_uplo_t uplo, double beta) {
    const int64_t N = 1100, K = 40, ldc = N + 3;
    std::mt19937_64 rng(9);
    const auto a = random_matrix<double>(N * K, rng), a2 = a, c0 = random_matrix<double>(N * ldc, rng);
    auto full = c0;
    CHECK(crtblas_dgemm(ctxs[0], CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, N, N, K, 1.5, a.data(), K, a2.data(),
                        K, beta, full.data(), ldc, nullptr) == CRTBLAS_OK, "DGEMM for DSYRK");
    for (int64_t i = 0; i < N; ++i) {
        for (int64_t j = 0; j < ldc; ++j) {
            if (j >= N || (uplo == CRTBLAS_LOWER ? j > i : j < i)) full[i * ldc + j] = c0[i * ldc + j];
        }
    }
    for (auto *ctx : ctxs) {
        auto out = c0;
        CHECK(crtblas_dsyrk(ctx, CRTBLAS_ROW_MAJOR, uplo, CRTBLAS_NO_TRANS, N, K, 1.5, a.data(), K, beta, out.data(), ldc,
                            nullptr) == CRTBLAS_OK, "DSYRK");
        CHECK(same(out, full), "DSYRK differs from DGEMM or changed the other triangle");
    }
    std::printf("  PASS DSYRK %s beta=%g\n", uplo == CRTBLAS_LOWER ? "lower" : "upper", beta);
}

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : nullptr;
    unsetenv("CRTBLAS_NO_DIRECT_UPLOAD");
    crtblas_ctx_t *direct = crtblas_create(dev);
    setenv("CRTBLAS_NO_DIRECT_UPLOAD", "1", 1);
    crtblas_ctx_t *pieces = crtblas_create(dev);
    CHECK(direct && pieces, "Failed to open device");
    std::printf("=== Transfer Suite on %s ===\n", crtblas_device_info(direct)->name);
    crtblas_ctx_t *const ctxs[2] = {direct, pieces};

    test_gemm<double>(ctxs, {1100, 1000, 40, 0, true, false, false, 1, 0});   // large C
    test_gemm<double>(ctxs, {1100, 1000, 40, 7, false, false, true, -2, 0.5}); // large C, which is also an input
    test_gemm<double>(ctxs, {1100, 40, 1000, 5, true, true, false, 1, 0});    // large A
    test_gemm<double>(ctxs, {40, 1100, 1000, 0, false, false, false, 1, 1});  // large B
    test_gemm<double>(ctxs, {1100, 1000, 1050, 0, true, false, false, 1, 0}); // all large
    test_gemm<double>(ctxs, {3000, 3100, 8, 0, true, false, false, 1, 0});    // more pieces than can be on the way
    test_gemm<double>(ctxs, {3000, 8, 3100, 0, true, false, false, 1, 0});
    test_gemm<double>(ctxs, {1, 40, 30000, 0, true, false, false, 1, 0});
    test_gemm<double>(ctxs, {2, 1200000, 1, 0, true, false, false, 1, 0});    // rows larger than a piece
    test_gemm<crtblas_f128_t>(ctxs, {800, 700, 40, 0, true, false, false, 3, 0});
    test_gemm<crtblas_f128_t>(ctxs, {800, 700, 40, 3, false, true, false, 2, 1});
    test_gemm<crtblas_f128_t>(ctxs, {800, 40, 700, 0, true, false, true, 3, 0});
    test_gemm<crtblas_f128_t>(ctxs, {2100, 2200, 8, 0, true, false, false, 3, 0});
    test_refused<double>(ctxs);
    test_refused<crtblas_f128_t>(ctxs);
    for (const double beta : {0.0, 0.5}) {
        test_syrk(ctxs, CRTBLAS_LOWER, beta);
        test_syrk(ctxs, CRTBLAS_UPPER, beta);
    }

    crtblas_destroy(pieces);
    crtblas_destroy(direct);
    std::puts("ALL TRANSFER TESTS PASS!");
}
