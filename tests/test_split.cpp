// Tests for products that do not fit in the GPU's buffers, which crtblas computes in blocks.
// A second context with a small CRTBLAS_MAX_BUFFER_MB splits products that the first one computes whole.
// Both must give the same bits, for DGEMM, ZGEMM and QGEMM.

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

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : nullptr;
    crtblas_ctx_t *whole = crtblas_create(dev);
#ifdef _WIN32
    _putenv_s("CRTBLAS_MAX_BUFFER_MB", "4");
#else
    setenv("CRTBLAS_MAX_BUFFER_MB", "4", 1);
#endif
    crtblas_ctx_t *small = crtblas_create(dev);
    CHECK(whole && small, "no device");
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
    crtblas_destroy(small);
    crtblas_destroy(whole);
    std::printf("ALL SPLIT TESTS PASS!\n");
}
