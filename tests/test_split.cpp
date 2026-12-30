// Tests for products that do not fit in the GPU's buffers, which crtblas computes in blocks.
// A second context with a small CRTBLAS_MAX_BUFFER_MB splits products that the first one computes whole.
// Both must give the same bits, for DGEMM, ZGEMM and QGEMM.
// Also tests products of a matrix and its own transpose, whole and in blocks: DSYRK, and DGEMM with A = B.

#include "crtblas.h"

#include <cmath>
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

static const crtblas_layout_t kRow = CRTBLAS_ROW_MAJOR, kCol = CRTBLAS_COL_MAJOR;
static const crtblas_trans_t kNo = CRTBLAS_NO_TRANS, kTrans = CRTBLAS_TRANS, kConj = CRTBLAS_CONJ_TRANS;
static const crtblas_accuracy_t kModes[] = {CRTBLAS_ACCURACY_FAST, CRTBLAS_ACCURACY_ACCURATE, CRTBLAS_ACCURACY_STRICT};

static crtblas_f128_t quad(double x) { // exact, also for the tiny difference that `hi + lo` would round away
    const __float128 q = x;
    crtblas_f128_t r;
    std::memcpy(&r, &q, sizeof(r));
    return r;
}

template <typename T> struct Type;
template <> struct Type<double> {
    static constexpr const char *name = "DGEMM";
    static constexpr auto gemm = crtblas_dgemm;
    static double make(double x, double) { return x; }
};
template <> struct Type<crtblas_c128_t> {
    static constexpr const char *name = "ZGEMM";
    static constexpr auto gemm = crtblas_zgemm;
    static crtblas_c128_t make(double x, double y) { return {x, y}; }
};
template <> struct Type<crtblas_f128_t> {
    static constexpr const char *name = "QGEMM";
    static constexpr auto gemm = crtblas_qgemm;
    static crtblas_f128_t make(double x, double) { return quad(x); }
};

template <typename T> static std::vector<T> random_matrix(size_t size, std::mt19937_64 &rng, int bits) {
    // Few bits, so that STRICT accepts them
    std::uniform_int_distribution<int64_t> dist(-(int64_t(1) << bits), int64_t(1) << bits);
    std::vector<T> x(size);
    for (T &v : x) {
        const double re = std::ldexp(double(dist(rng)), -bits), im = std::ldexp(double(dist(rng)), -bits);
        v = Type<T>::make(re, im);
    }
    return x;
}

template <typename T> static bool same(const std::vector<T> &x, const std::vector<T> &y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
}

template <typename T> static void test_same_bits(crtblas_ctx_t *whole, crtblas_ctx_t *small) {
    std::mt19937_64 rng(5);
    const T zero = Type<T>::make(0, 0), one = Type<T>::make(1, 0);
    // Split into both rows and columns, with more of either, and into rows or columns only
    const struct { int64_t M, N, K; } sizes[] = {{390, 530, 33}, {530, 390, 33}, {1100, 60, 40}, {60, 1100, 40}};
    int variant = 0;
    for (const auto &z : sizes) {
        for (crtblas_layout_t layout : {kRow, kCol}) {
            for (crtblas_trans_t ta : {kNo, kTrans, kConj}) {
                for (crtblas_trans_t tb : {kNo, kTrans, kConj}) {
                    const bool a_rows = (layout == kRow) == (ta == kNo), b_rows = (layout == kRow) == (tb == kNo);
                    const int64_t lda = (a_rows ? z.K : z.M) + 3, ldb = (b_rows ? z.N : z.K) + 2;
                    const int64_t ldc = (layout == kRow ? z.N : z.M) + 5;
                    const crtblas_accuracy_t mode = kModes[variant % 3];
                    const auto a = random_matrix<T>(lda * (a_rows ? z.M : z.K), rng, mode == CRTBLAS_ACCURACY_STRICT ? 20 : 52);
                    const auto b = random_matrix<T>(ldb * (b_rows ? z.K : z.N), rng, mode == CRTBLAS_ACCURACY_STRICT ? 20 : 52);
                    // Also covers the padding after each row of C, which must not change
                    auto c = random_matrix<T>(ldc * (layout == kRow ? z.M : z.N), rng, 30), d = c;
                    const bool update = variant / 3 % 2;
                    const T alpha = update ? Type<T>::make(-1.5, 0.25) : one, beta = update ? Type<T>::make(0.75, -2) : zero;
                    crtblas_timing_t t{};
                    crtblas_set_accuracy(whole, mode);
                    crtblas_set_accuracy(small, mode);
                    CHECK(Type<T>::gemm(whole, layout, ta, tb, z.M, z.N, z.K, alpha, a.data(), lda, b.data(), ldb, beta,
                                        c.data(), ldc, nullptr) == CRTBLAS_OK, "%s failed", Type<T>::name);
                    const crtblas_status_t rc = Type<T>::gemm(small, layout, ta, tb, z.M, z.N, z.K, alpha, a.data(), lda,
                                                              b.data(), ldb, beta, d.data(), ldc, &t);
                    CHECK(rc == CRTBLAS_OK, "%s in blocks failed (rc=%d flags=0x%x)", Type<T>::name, int(rc), t.flags);
                    CHECK(same(c, d), "%s differs in blocks: %lldx%lldx%lld layout=%d ta=%d tb=%d mode=%d", Type<T>::name,
                          (long long)z.M, (long long)z.N, (long long)z.K, int(layout), int(ta), int(tb), int(mode));
                    ++variant;
                }
            }
        }
    }
    std::printf("  PASS %s in blocks gives the same bits (4 shapes x 2 layouts x {N, T, C} x {N, T, C})\n", Type<T>::name);
}

template <typename T> static void test_overlap_and_refusal(crtblas_ctx_t *whole, crtblas_ctx_t *small) {
    std::mt19937_64 rng(6);
    const T zero = Type<T>::make(0, 0), one = Type<T>::make(1, 0);
    const int64_t N = 500;
    const auto a = random_matrix<T>(N * N, rng, 40);
    for (crtblas_ctx_t *ctx : {whole, small}) crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);

    // C = A * C, C = C * A and C = C * C
    for (int which = 1; which < 4; ++which) {
        auto c = random_matrix<T>(N * N, rng, 40), d = c;
        CHECK(Type<T>::gemm(whole, kRow, kNo, kTrans, N, N, N, one, which & 1 ? c.data() : a.data(), N,
                            which & 2 ? c.data() : a.data(), N, zero, c.data(), N, nullptr) == CRTBLAS_OK, "failed");
        CHECK(Type<T>::gemm(small, kRow, kNo, kTrans, N, N, N, one, which & 1 ? d.data() : a.data(), N,
                            which & 2 ? d.data() : a.data(), N, zero, d.data(), N, nullptr) == CRTBLAS_OK, "failed");
        CHECK(same(c, d), "%s with overlapping matrices differs in blocks", Type<T>::name);
    }

    // The last block has a NaN: a product that adds to C must leave all of C as it was
    auto bad = a;
    bad[N * N - 1] = Type<T>::make(std::numeric_limits<double>::quiet_NaN(), 0);
    auto c = random_matrix<T>(N * N, rng, 40);
    const auto before = c;
    for (crtblas_accuracy_t mode : kModes) {
        crtblas_set_accuracy(small, mode);
        CHECK(Type<T>::gemm(small, kRow, kNo, kNo, N, N, N, one, bad.data(), N, a.data(), N, one, c.data(), N, nullptr) ==
                  CRTBLAS_ERR_FALLBACK, "NaN accepted");
        CHECK(same(c, before), "%s changed C although it was refused", Type<T>::name);
    }

    // Still usable, and K is never split
    crtblas_set_accuracy(small, CRTBLAS_ACCURACY_FAST);
    CHECK(Type<T>::gemm(small, kRow, kNo, kNo, N, N, N, one, a.data(), N, a.data(), N, one, c.data(), N, nullptr) == CRTBLAS_OK,
          "failed after a refusal");
    const std::vector<T> ones(131072, one);
    T x = one;
    CHECK(Type<T>::gemm(small, kRow, kNo, kNo, 1, 1, 131072, one, ones.data(), 131072, ones.data(), 1, zero, &x, 1, nullptr) ==
              CRTBLAS_ERR_FALLBACK, "too large K accepted");
    std::printf("  PASS %s in blocks: overlapping matrices, and C stays as it was after a refusal\n", Type<T>::name);
}

// ACCURATE must judge a wide spread by the result in every block, also if A was split with an earlier one.
static void test_accurate(crtblas_ctx_t *small) {
    const int64_t M = 200, N = 900, K = 40;
    std::mt19937_64 rng(8);
    std::uniform_real_distribution<double> dist(1.0, 2.0);
    std::vector<double> a(M * K), b(K * N), c(M * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = dist(rng) * (i % 3 ? 1.0 : 0x1p-45);
    for (double &x : b) x = dist(rng);
    crtblas_set_accuracy(small, CRTBLAS_ACCURACY_ACCURATE);
    crtblas_timing_t t{};
    auto run = [&] { return crtblas_dgemm(small, kRow, kNo, kNo, M, N, K, 1, a.data(), K, b.data(), N, 0, c.data(), N, &t); };
    CHECK(run() == CRTBLAS_OK && (t.flags & CRTBLAS_FLAG_SPREAD) && !(t.flags & CRTBLAS_FLAG_INACCURATE),
          "harmless spread refused in blocks (flags=0x%x)", t.flags);
    // The last column only meets the tiny entries of A. Its own exponents have no spread.
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t i = 0; i < M; ++i) a[i * K + k] = dist(rng) * (k % 2 ? 1.0 : 0x1p-45);
        b[k * N + N - 1] = k % 2 ? 0.0 : dist(rng);
    }
    CHECK(run() == CRTBLAS_ERR_FALLBACK && (t.flags & CRTBLAS_FLAG_INACCURATE),
          "harmful spread accepted in blocks (flags=0x%x)", t.flags);
    std::printf("  PASS ACCURATE checks every block\n");
}

// A matrix times its own transpose takes a shorter path. It must give the same bits as with a copy as B.
static void test_symmetric(crtblas_ctx_t *whole, crtblas_ctx_t *small) {
    std::mt19937_64 rng(9);
    const struct { int64_t N, K; } sizes[] = {{1, 1}, {63, 200}, {129, 65}, {530, 33}, {700, 90}};
    int variant = 0;
    for (const auto &z : sizes) {
        for (crtblas_layout_t layout : {kRow, kCol}) {
            for (crtblas_trans_t trans : {kNo, kTrans, kConj}) {
                for (int update = 0; update < 2; ++update) {
                    const bool a_rows = (layout == kRow) == (trans == kNo);
                    const int64_t N = z.N, K = z.K, lda = (a_rows ? K : N) + 3, ldc = N + 5;
                    const crtblas_accuracy_t mode = kModes[variant++ % 3];
                    const auto a = random_matrix<double>(lda * (a_rows ? N : K), rng, mode == CRTBLAS_ACCURACY_STRICT ? 20 : 52);
                    const auto b = a;
                    const auto c0 = random_matrix<double>(ldc * N, rng, 30);
                    const double alpha = update ? -1.5 : 1.0, beta = update ? 0.75 : 0.0;
                    const crtblas_trans_t other = trans == kNo ? kTrans : kNo;
                    auto expected = c0;
                    crtblas_set_accuracy(whole, mode);
                    crtblas_set_accuracy(small, mode);
                    CHECK(crtblas_dgemm(whole, layout, trans, other, N, N, K, alpha, a.data(), lda, b.data(), lda, beta,
                                        expected.data(), ldc, nullptr) == CRTBLAS_OK, "DGEMM failed");
                    for (crtblas_ctx_t *ctx : {whole, small}) {
                        const char *how = ctx == whole ? "whole" : "in blocks";
                        auto c = c0;
                        CHECK(crtblas_dgemm(ctx, layout, trans, other, N, N, K, alpha, a.data(), lda, a.data(), lda, beta,
                                            c.data(), ldc, nullptr) == CRTBLAS_OK, "DGEMM with A = B failed");
                        CHECK(same(c, expected), "DGEMM with A = B differs %s (N=%lld K=%lld layout=%d trans=%d)", how,
                              (long long)N, (long long)K, int(layout), int(trans));
                        for (crtblas_uplo_t uplo : {CRTBLAS_UPPER, CRTBLAS_LOWER}) {
                            // Other values than in the triangle, also NaN, must neither change nor matter
                            auto in = c0, want = expected;
                            for (int64_t i = 0; i < N; ++i) {
                                for (int64_t j = 0; j < ldc; ++j) {
                                    const bool upper_part = layout == kRow ? j >= i : j <= i;
                                    const bool lower_part = layout == kRow ? j <= i : j >= i;
                                    if (j < N && (uplo == CRTBLAS_UPPER ? upper_part : lower_part)) continue;
                                    in[i * ldc + j] = want[i * ldc + j] = std::numeric_limits<double>::quiet_NaN();
                                }
                            }
                            CHECK(crtblas_dsyrk(ctx, layout, uplo, trans, N, K, alpha, a.data(), lda, beta, in.data(), ldc,
                                                nullptr) == CRTBLAS_OK, "DSYRK failed");
                            CHECK(same(in, want), "DSYRK differs %s (N=%lld K=%lld layout=%d trans=%d uplo=%d)", how,
                                  (long long)N, (long long)K, int(layout), int(trans), int(uplo));
                        }
                    }
                }
            }
        }
    }

    const int64_t N = 500;
    for (crtblas_ctx_t *ctx : {whole, small}) {
        // Refused: a NaN in the last row, and in ACCURATE an element that only adds large times tiny
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
        auto a = random_matrix<double>(N * N, rng, 40), c = random_matrix<double>(N * N, rng, 40);
        const auto before = c;
        auto run = [&](double alpha, double beta) {
            return crtblas_dsyrk(ctx, kRow, CRTBLAS_LOWER, kNo, N, N, alpha, a.data(), N, beta, c.data(), N, nullptr);
        };
        const double last = a[N * N - 1];
        a[N * N - 1] = std::numeric_limits<double>::quiet_NaN();
        CHECK(run(1, 1) == CRTBLAS_ERR_FALLBACK && same(c, before), "NaN accepted, or C changed");
        a[N * N - 1] = last;
        CHECK(run(1, 1) == CRTBLAS_OK, "failed after a refusal");
        c = before;
        for (int64_t k = 0; k < N; ++k) {
            a[k] = (k % 2 ? 1.0 : 0x1p-45) / 3;
            a[(N - 1) * N + k] = (k % 2 ? 0x1p-45 : 1.0) / 3;
        }
        CHECK(run(1, 1) == CRTBLAS_ERR_FALLBACK && same(c, before), "harmful spread accepted, or C changed");

        // alpha = 0 must not read A, and only scale the triangle
        a.assign(N * N, std::numeric_limits<double>::quiet_NaN());
        CHECK(run(0, 2) == CRTBLAS_OK, "alpha = 0 failed");
        for (int64_t i = 0; i < N * N; ++i) {
            CHECK(c[i] == (i % N <= i / N ? 2 : 1) * before[i], "alpha = 0 is wrong at %lld", (long long)i);
        }
        CHECK(crtblas_dsyrk(ctx, kRow, crtblas_uplo_t(0), kNo, N, N, 1, a.data(), N, 0, c.data(), N, nullptr) ==
                  CRTBLAS_ERR_INVALID_ARG, "invalid uplo accepted");
        CHECK(crtblas_dsyrk(ctx, kRow, CRTBLAS_LOWER, kNo, N, N, 1, a.data(), N, 0, c.data(), N - 1, nullptr) ==
                  CRTBLAS_ERR_INVALID_ARG, "too small ldc accepted");
    }

    // The same matrix in GPU memory
    crtblas_set_accuracy(whole, CRTBLAS_ACCURACY_ACCURATE);
    const auto a = random_matrix<double>(N * N, rng, 52);
    std::vector<double> expected(N * N), c(N * N);
    const size_t bytes = N * N * sizeof(double);
    crtblas_buf_t *da = crtblas_buf_alloc(whole, bytes), *db = crtblas_buf_alloc(whole, bytes),
                  *dc = crtblas_buf_alloc(whole, bytes);
    CHECK(da && db && dc && crtblas_buf_upload(whole, da, 0, a.data(), bytes) == CRTBLAS_OK &&
              crtblas_buf_upload(whole, db, 0, a.data(), bytes) == CRTBLAS_OK, "GPU buffers failed");
    for (auto *second : {db, da}) {
        CHECK(crtblas_dgemm_dev(whole, kRow, kTrans, kNo, N, N, N, 1, da, N, second, N, 0, dc, N, nullptr) == CRTBLAS_OK &&
                  crtblas_buf_download(whole, dc, 0, (second == db ? expected : c).data(), bytes) == CRTBLAS_OK, "failed");
    }
    CHECK(same(c, expected), "DGEMM of a GPU buffer with itself differs");
    for (auto *buf : {da, db, dc}) crtblas_buf_free(whole, buf);
    std::printf("  PASS DSYRK, and DGEMM with A = B, give the same bits as DGEMM, whole and in blocks\n");
}

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : nullptr;
    crtblas_ctx_t *whole = crtblas_create(dev);
#ifdef _WIN32
    _putenv_s("CRTBLAS_NARROW_STRIPS", "1");
    crtblas_ctx_t *strips = crtblas_create(dev);
    _putenv_s("CRTBLAS_NARROW_STRIPS", "8");
    crtblas_ctx_t *uneven = crtblas_create(dev);
    _putenv_s("CRTBLAS_NARROW_STRIPS", "0");
    _putenv_s("CRTBLAS_MAX_BUFFER_MB", "4");
#else
    setenv("CRTBLAS_NARROW_STRIPS", "1", 1);
    crtblas_ctx_t *strips = crtblas_create(dev);
    setenv("CRTBLAS_NARROW_STRIPS", "8", 1);
    crtblas_ctx_t *uneven = crtblas_create(dev);
    setenv("CRTBLAS_NARROW_STRIPS", "0", 1);
    setenv("CRTBLAS_MAX_BUFFER_MB", "4", 1);
#endif
    crtblas_ctx_t *small = crtblas_create(dev);
    CHECK(whole && strips && uneven && small, "no device");
    std::printf("=== Split Suite on [%u] %s ===\n", crtblas_device_info(small)->index, crtblas_device_info(small)->name);

    // This helper never splits, so it shows that the test products really need it
    std::vector<double> a(1100 * 60, 1.0), c(1100 * 60);
    CHECK(crtblas_dgemm_debug_sums(small, 1100, 60, 60, a.data(), a.data(), nullptr, c.data(), nullptr) ==
              CRTBLAS_ERR_FALLBACK, "the buffer limit has no effect");

    test_same_bits<double>(whole, small);
    test_same_bits<crtblas_c128_t>(whole, small);
    test_same_bits<crtblas_f128_t>(whole, small);
    test_overlap_and_refusal<double>(whole, small);
    test_overlap_and_refusal<crtblas_c128_t>(whole, small);
    test_overlap_and_refusal<crtblas_f128_t>(whole, small);
    test_accurate(small);
    test_symmetric(whole, small);
    std::printf("The same, but in one piece with one column of tiles per dispatch:\n");
    test_same_bits<double>(whole, strips);
    test_same_bits<crtblas_f128_t>(whole, strips);
    test_symmetric(whole, strips);
    // With tiles of 64 and of 128, N = 1100 leaves a rest that goes into the last strip, and N = 530 one that does not
    std::printf("The same, but in strips of at least 8 tiles, with a rest:\n");
    test_same_bits<double>(whole, uneven);
    test_same_bits<crtblas_f128_t>(whole, uneven);
    crtblas_destroy(small);
    crtblas_destroy(uneven);
    crtblas_destroy(strips);
    crtblas_destroy(whole);
    std::printf("ALL SPLIT TESTS PASS!\n");
}
