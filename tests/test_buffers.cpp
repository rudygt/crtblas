// Tests for GPU-resident buffers (crtblas_buf_*, crtblas_dgemm_dev, crtblas_qgemm_dev).
// Verifies lifecycle, bounds/error guards, bit-exact parity with host crtblas_dgemm/qgemm
// across all 8 (layout x transA x transB) combinations with non-contiguous strides & canaries,
// A == B aliasing, multi-step GPU-resident chains, alpha/beta edge cases, accuracy modes,
// interleaving host and device GEMM calls, and the eigensolver's way out when GPU memory is tight.

#include "crtblas.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// Fault injection for the eigensolver: device operation number `fail_at` fails, and a host GEMM does
// not fit in GPU memory next to resident buffers if `tight` is set.
namespace fault {
int fail_at = -1, device_ops = 0, live = 0;
bool tight = false;
bool now() { return device_ops++ == fail_at; }

crtblas_buf_t *alloc(crtblas_ctx_t *ctx, size_t bytes) {
    crtblas_buf_t *buf = crtblas_buf_alloc(ctx, bytes);
    live += buf != nullptr;
    return buf;
}
void free(crtblas_ctx_t *ctx, crtblas_buf_t *buf) {
    --live;
    crtblas_buf_free(ctx, buf);
}
template <class... T> crtblas_status_t upload(T... args) {
    return now() ? CRTBLAS_ERR_VULKAN : crtblas_buf_upload(args...);
}
template <class... T> crtblas_status_t download(T... args) {
    return now() ? CRTBLAS_ERR_VULKAN : crtblas_buf_download(args...);
}
template <class... T> crtblas_status_t qgemm_dev(T... args) {
    return now() ? CRTBLAS_ERR_VULKAN : crtblas_qgemm_dev(args...);
}
template <class... T> crtblas_status_t qgemm(T... args) {
    return tight && live ? CRTBLAS_ERR_VULKAN : crtblas_qgemm(args...);
}
} // namespace fault

#define crtblas_buf_alloc fault::alloc
#define crtblas_buf_free fault::free
#define crtblas_buf_upload fault::upload
#define crtblas_buf_download fault::download
#define crtblas_qgemm_dev fault::qgemm_dev
#define crtblas_qgemm fault::qgemm
#include "../examples/fp128_eigen.hpp"
#undef crtblas_buf_alloc
#undef crtblas_buf_free
#undef crtblas_buf_upload
#undef crtblas_buf_download
#undef crtblas_qgemm_dev
#undef crtblas_qgemm

static void die(const char *msg, int line) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
}
#define CHECK(cond) do { if (!(cond)) die(#cond, __LINE__); } while (0)

static crtblas_f128_t f128_from_double(double v) {
    __float128 q = static_cast<__float128>(v);
    crtblas_f128_t out{};
    std::memcpy(&out, &q, sizeof(out));
    return out;
}

static crtblas_f128_t f128_from_q(__float128 q) {
    crtblas_f128_t out{};
    std::memcpy(&out, &q, sizeof(out));
    return out;
}

static void test_lifecycle_and_bounds(crtblas_ctx_t *ctx, const char *dev_spec) {
    CHECK(crtblas_buf_alloc(nullptr, 64) == nullptr);
    CHECK(crtblas_buf_alloc(ctx, 0) == nullptr);
    CHECK(crtblas_buf_size(nullptr) == 0);
    crtblas_buf_free(ctx, nullptr);

    const size_t n = 128;
    const size_t bytes = n * sizeof(double);
    crtblas_buf_t *buf = crtblas_buf_alloc(ctx, bytes);
    CHECK(buf != nullptr);
    CHECK(crtblas_buf_size(buf) == bytes);

    std::vector<double> src(n), dst(n, -99.0);
    for (size_t i = 0; i < n; ++i) src[i] = static_cast<double>(i) * 0.25 - 10.0;

    CHECK(crtblas_buf_upload(ctx, buf, 0, src.data(), bytes) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, buf, 0, dst.data(), bytes) == CRTBLAS_OK);
    CHECK(std::memcmp(src.data(), dst.data(), bytes) == 0);

    // Partial offset upload/download + zero-byte no-op
    double patch[4] = {101.5, -202.25, 303.75, -404.125};
    CHECK(crtblas_buf_upload(ctx, buf, 16 * sizeof(double), patch, sizeof(patch)) == CRTBLAS_OK);
    double readback[4] = {};
    CHECK(crtblas_buf_download(ctx, buf, 16 * sizeof(double), readback, sizeof(readback)) == CRTBLAS_OK);
    CHECK(std::memcmp(patch, readback, sizeof(patch)) == 0);
    CHECK(crtblas_buf_upload(ctx, buf, bytes, nullptr, 0) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, buf, bytes, nullptr, 0) == CRTBLAS_OK);

    // Out-of-bounds & null pointer guards
    CHECK(crtblas_buf_upload(ctx, buf, 0, nullptr, 8) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_buf_download(ctx, buf, 0, nullptr, 8) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_buf_upload(ctx, buf, bytes, patch, 8) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_buf_upload(ctx, buf, bytes - 4, patch, 8) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_buf_download(ctx, buf, SIZE_MAX - 4, readback, 8) == CRTBLAS_ERR_INVALID_ARG);

    // Cross-context ownership guard
    crtblas_ctx_t *ctx2 = crtblas_create(dev_spec);
    if (ctx2) {
        CHECK(crtblas_buf_upload(ctx2, buf, 0, src.data(), bytes) == CRTBLAS_ERR_INVALID_ARG);
        CHECK(crtblas_buf_download(ctx2, buf, 0, dst.data(), bytes) == CRTBLAS_ERR_INVALID_ARG);
        crtblas_buf_t *b2 = crtblas_buf_alloc(ctx2, bytes);
        CHECK(b2 != nullptr);
        CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                                4, 4, 4, 1.0, b2, 4, buf, 4, 0.0, buf, 4, nullptr) == CRTBLAS_ERR_INVALID_ARG);
        crtblas_buf_free(ctx2, b2);
        crtblas_destroy(ctx2);
    }

    crtblas_buf_free(ctx, buf);
    std::printf("  PASS buffer lifecycle, offset transfers, bounds & cross-context guards\n");
}

static void test_dgemm_dev_layouts_and_strides(crtblas_ctx_t *ctx) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);

    const int64_t M = 37, N = 29, K = 43;
    const double canary = -777.125;

    for (int lay = 0; lay < 2; ++lay) {
        crtblas_layout_t layout = lay ? CRTBLAS_COL_MAJOR : CRTBLAS_ROW_MAJOR;
        for (int ta_i = 0; ta_i < 2; ++ta_i) {
            for (int tb_i = 0; tb_i < 2; ++tb_i) {
                crtblas_trans_t ta = ta_i ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS;
                crtblas_trans_t tb = tb_i ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS;

                int64_t a_out = (lay == 0) ? (ta_i ? K : M) : (ta_i ? M : K);
                int64_t a_in  = (lay == 0) ? (ta_i ? M : K) : (ta_i ? K : M);
                int64_t b_out = (lay == 0) ? (tb_i ? N : K) : (tb_i ? K : N);
                int64_t b_in  = (lay == 0) ? (tb_i ? K : N) : (tb_i ? N : K);
                int64_t c_out = (lay == 0) ? M : N;
                int64_t c_in  = (lay == 0) ? N : M;

                int64_t lda = a_in + 5;
                int64_t ldb = b_in + 7;
                int64_t ldc = c_in + 9;

                std::vector<double> hA(static_cast<size_t>(a_out * lda), canary);
                std::vector<double> hB(static_cast<size_t>(b_out * ldb), canary);
                std::vector<double> hC_ref(static_cast<size_t>(c_out * ldc), canary);
                std::vector<double> hC_dev(static_cast<size_t>(c_out * ldc), canary);

                for (int64_t i = 0; i < a_out; ++i)
                    for (int64_t j = 0; j < a_in; ++j) hA[i * lda + j] = dist(rng);
                for (int64_t i = 0; i < b_out; ++i)
                    for (int64_t j = 0; j < b_in; ++j) hB[i * ldb + j] = dist(rng);
                for (int64_t i = 0; i < c_out; ++i)
                    for (int64_t j = 0; j < c_in; ++j) hC_ref[i * ldc + j] = hC_dev[i * ldc + j] = dist(rng);

                const double alpha = -1.75, beta = 0.625;
                CHECK(crtblas_dgemm(ctx, layout, ta, tb, M, N, K,
                                    alpha, hA.data(), lda, hB.data(), ldb,
                                    beta, hC_ref.data(), ldc, nullptr) == CRTBLAS_OK);

                crtblas_buf_t *dA = crtblas_buf_alloc(ctx, hA.size() * sizeof(double));
                crtblas_buf_t *dB = crtblas_buf_alloc(ctx, hB.size() * sizeof(double));
                crtblas_buf_t *dC = crtblas_buf_alloc(ctx, hC_dev.size() * sizeof(double));
                CHECK(dA && dB && dC);
                CHECK(crtblas_buf_upload(ctx, dA, 0, hA.data(), hA.size() * sizeof(double)) == CRTBLAS_OK);
                CHECK(crtblas_buf_upload(ctx, dB, 0, hB.data(), hB.size() * sizeof(double)) == CRTBLAS_OK);
                CHECK(crtblas_buf_upload(ctx, dC, 0, hC_dev.data(), hC_dev.size() * sizeof(double)) == CRTBLAS_OK);

                crtblas_timing_t t{};
                CHECK(crtblas_dgemm_dev(ctx, layout, ta, tb, M, N, K,
                                        alpha, dA, lda, dB, ldb,
                                        beta, dC, ldc, &t) == CRTBLAS_OK);
                CHECK(crtblas_buf_download(ctx, dC, 0, hC_dev.data(), hC_dev.size() * sizeof(double)) == CRTBLAS_OK);

                // Bit-exact match with host crtblas_dgemm AND intact padding canaries
                CHECK(std::memcmp(hC_ref.data(), hC_dev.data(), hC_ref.size() * sizeof(double)) == 0);
                for (int64_t i = 0; i < c_out; ++i)
                    for (int64_t j = c_in; j < ldc; ++j) CHECK(hC_dev[i * ldc + j] == canary);

                crtblas_buf_free(ctx, dA);
                crtblas_buf_free(ctx, dB);
                crtblas_buf_free(ctx, dC);
            }
        }
    }
    std::printf("  PASS crtblas_dgemm_dev bit-exact parity across all 8 layouts/transposes + strides & canaries\n");
}

static void test_qgemm_dev_layouts_and_chain(crtblas_ctx_t *ctx) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    const int64_t M = 23, N = 19, K = 27;
    const crtblas_f128_t one  = f128_from_double(1.0);
    const crtblas_f128_t mone = f128_from_double(-1.0);
    const crtblas_f128_t zero = f128_from_double(0.0);
    const crtblas_f128_t canary = f128_from_double(-333.5);

    auto rand_q = [&]() {
        __float128 q = static_cast<__float128>(dist(rng)) +
                       static_cast<__float128>(dist(rng)) * static_cast<__float128>(std::ldexp(1.0, -55));
        return f128_from_q(q);
    };

    for (int lay = 0; lay < 2; ++lay) {
        crtblas_layout_t layout = lay ? CRTBLAS_COL_MAJOR : CRTBLAS_ROW_MAJOR;
        for (int ta_i = 0; ta_i < 2; ++ta_i) {
            for (int tb_i = 0; tb_i < 2; ++tb_i) {
                crtblas_trans_t ta = ta_i ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS;
                crtblas_trans_t tb = tb_i ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS;

                int64_t a_out = (lay == 0) ? (ta_i ? K : M) : (ta_i ? M : K);
                int64_t a_in  = (lay == 0) ? (ta_i ? M : K) : (ta_i ? K : M);
                int64_t b_out = (lay == 0) ? (tb_i ? N : K) : (tb_i ? K : N);
                int64_t b_in  = (lay == 0) ? (tb_i ? K : N) : (tb_i ? N : K);
                int64_t c_out = (lay == 0) ? M : N;
                int64_t c_in  = (lay == 0) ? N : M;

                int64_t lda = a_in + 3;
                int64_t ldb = b_in + 4;
                int64_t ldc = c_in + 5;

                std::vector<crtblas_f128_t> hA(static_cast<size_t>(a_out * lda), canary);
                std::vector<crtblas_f128_t> hB(static_cast<size_t>(b_out * ldb), canary);
                std::vector<crtblas_f128_t> hC_ref(static_cast<size_t>(c_out * ldc), canary);
                std::vector<crtblas_f128_t> hC_dev(static_cast<size_t>(c_out * ldc), canary);

                for (int64_t i = 0; i < a_out; ++i)
                    for (int64_t j = 0; j < a_in; ++j) hA[i * lda + j] = rand_q();
                for (int64_t i = 0; i < b_out; ++i)
                    for (int64_t j = 0; j < b_in; ++j) hB[i * ldb + j] = rand_q();

                crtblas_f128_t alpha = ((lay + ta_i + tb_i) & 1) ? mone : one;
                CHECK(crtblas_qgemm(ctx, layout, ta, tb, M, N, K,
                                    alpha, hA.data(), lda, hB.data(), ldb,
                                    zero, hC_ref.data(), ldc, nullptr) == CRTBLAS_OK);

                crtblas_buf_t *dA = crtblas_buf_alloc(ctx, hA.size() * sizeof(crtblas_f128_t));
                crtblas_buf_t *dB = crtblas_buf_alloc(ctx, hB.size() * sizeof(crtblas_f128_t));
                crtblas_buf_t *dC = crtblas_buf_alloc(ctx, hC_dev.size() * sizeof(crtblas_f128_t));
                CHECK(dA && dB && dC);
                CHECK(crtblas_buf_upload(ctx, dA, 0, hA.data(), hA.size() * sizeof(crtblas_f128_t)) == CRTBLAS_OK);
                CHECK(crtblas_buf_upload(ctx, dB, 0, hB.data(), hB.size() * sizeof(crtblas_f128_t)) == CRTBLAS_OK);
                CHECK(crtblas_buf_upload(ctx, dC, 0, hC_dev.data(), hC_dev.size() * sizeof(crtblas_f128_t)) == CRTBLAS_OK);

                CHECK(crtblas_qgemm_dev(ctx, layout, ta, tb, M, N, K,
                                        alpha, dA, lda, dB, ldb,
                                        zero, dC, ldc, nullptr) == CRTBLAS_OK);
                CHECK(crtblas_buf_download(ctx, dC, 0, hC_dev.data(), hC_dev.size() * sizeof(crtblas_f128_t)) == CRTBLAS_OK);
                CHECK(std::memcmp(hC_ref.data(), hC_dev.data(), hC_ref.size() * sizeof(crtblas_f128_t)) == 0);

                crtblas_buf_free(ctx, dA);
                crtblas_buf_free(ctx, dB);
                crtblas_buf_free(ctx, dC);
            }
        }
    }

    // Multi-step GPU-resident chain + A == B aliasing: G = X'X, Y = A*X, S = X'*Y
    const int64_t S = 32;
    const size_t nbytes = static_cast<size_t>(S * S) * sizeof(crtblas_f128_t);
    std::vector<crtblas_f128_t> hA(S * S), hX(S * S), hG_ref(S * S), hY_ref(S * S), hS_ref(S * S);
    std::vector<crtblas_f128_t> hG_dev(S * S), hS_dev(S * S);
    for (size_t i = 0; i < S * S; ++i) { hA[i] = rand_q(); hX[i] = rand_q(); }

    CHECK(crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                        one, hX.data(), S, hX.data(), S, zero, hG_ref.data(), S, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                        one, hA.data(), S, hX.data(), S, zero, hY_ref.data(), S, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                        one, hX.data(), S, hY_ref.data(), S, zero, hS_ref.data(), S, nullptr) == CRTBLAS_OK);

    crtblas_buf_t *dA = crtblas_buf_alloc(ctx, nbytes);
    crtblas_buf_t *dX = crtblas_buf_alloc(ctx, nbytes);
    crtblas_buf_t *dY = crtblas_buf_alloc(ctx, nbytes);
    crtblas_buf_t *dOut = crtblas_buf_alloc(ctx, nbytes);
    CHECK(dA && dX && dY && dOut);
    CHECK(crtblas_buf_upload(ctx, dA, 0, hA.data(), nbytes) == CRTBLAS_OK);
    CHECK(crtblas_buf_upload(ctx, dX, 0, hX.data(), nbytes) == CRTBLAS_OK);

    // G = X'X (A == B aliasing)
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                            one, dX, S, dX, S, zero, dOut, S, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, dOut, 0, hG_dev.data(), nbytes) == CRTBLAS_OK);
    CHECK(std::memcmp(hG_ref.data(), hG_dev.data(), nbytes) == 0);

    // Y = A*X (stays on GPU) -> S = X'*Y
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                            one, dA, S, dX, S, zero, dY, S, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                            one, dX, S, dY, S, zero, dOut, S, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, dOut, 0, hS_dev.data(), nbytes) == CRTBLAS_OK);
    CHECK(std::memcmp(hS_ref.data(), hS_dev.data(), nbytes) == 0);

    // Interleaved host call after device calls must not use stale descriptors
    std::vector<crtblas_f128_t> hS_host2(S * S);
    CHECK(crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS, S, S, S,
                        one, hX.data(), S, hY_ref.data(), S, zero, hS_host2.data(), S, nullptr) == CRTBLAS_OK);
    CHECK(std::memcmp(hS_ref.data(), hS_host2.data(), nbytes) == 0);

    crtblas_buf_free(ctx, dA);
    crtblas_buf_free(ctx, dX);
    crtblas_buf_free(ctx, dY);
    crtblas_buf_free(ctx, dOut);
    std::printf("  PASS crtblas_qgemm_dev all 8 layouts/transposes, A==B aliasing, GPU chain & host interleave\n");
}

static void test_edge_and_accuracy_guards(crtblas_ctx_t *ctx) {
    const int64_t N = 16;
    const size_t bytes64 = static_cast<size_t>(N * N) * sizeof(double);
    const size_t bytes128 = static_cast<size_t>(N * N) * sizeof(crtblas_f128_t);

    crtblas_buf_t *dA = crtblas_buf_alloc(ctx, bytes64);
    crtblas_buf_t *dB = crtblas_buf_alloc(ctx, bytes64);
    crtblas_buf_t *dC = crtblas_buf_alloc(ctx, bytes64);
    CHECK(dA && dB && dC);

    // C aliasing A or B must be rejected
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 1.0, dA, N, dB, N, 0.0, dA, N, nullptr) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 1.0, dA, N, dB, N, 0.0, dB, N, nullptr) == CRTBLAS_ERR_INVALID_ARG);

    // alpha == 0.0 with NaNs in A, B must succeed and zero/scale C without touching A, B
    std::vector<double> nans(N * N, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> hC(N * N, 3.5), out(N * N);
    CHECK(crtblas_buf_upload(ctx, dA, 0, nans.data(), bytes64) == CRTBLAS_OK);
    CHECK(crtblas_buf_upload(ctx, dB, 0, nans.data(), bytes64) == CRTBLAS_OK);
    CHECK(crtblas_buf_upload(ctx, dC, 0, hC.data(), bytes64) == CRTBLAS_OK);
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 0.0, dA, N, dB, N, 2.0, dC, N, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, dC, 0, out.data(), bytes64) == CRTBLAS_OK);
    for (double v : out) CHECK(v == 7.0);
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 0.0, dA, N, dB, N, 0.0, dC, N, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, dC, 0, out.data(), bytes64) == CRTBLAS_OK);
    for (double v : out) CHECK(v == 0.0);

    // NaN in A with alpha == 1.0 must trigger CRTBLAS_ERR_FALLBACK + CRTBLAS_FLAG_NONFINITE
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    crtblas_timing_t t{};
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_NONFINITE) != 0);

    // Wide spread in ACCURATE and STRICT modes must trigger CRTBLAS_ERR_FALLBACK
    std::vector<double> wide(N * N, 0.0), eye(N * N, 0.0);
    for (int64_t i = 0; i < N; ++i) { wide[i * N + i] = 1.0; eye[i * N + i] = 1.0; }
    wide[1] = std::ldexp(1.0, -30) + std::ldexp(1.0, -56);
    CHECK(crtblas_buf_upload(ctx, dA, 0, wide.data(), bytes64) == CRTBLAS_OK);
    CHECK(crtblas_buf_upload(ctx, dB, 0, eye.data(), bytes64) == CRTBLAS_OK);
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_SPREAD) != 0);
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_STRICT);
    CHECK(crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_TRUNCATED) != 0);

    // FP128 unsupported alpha/beta guard + aliasing guard
    crtblas_buf_t *qA = crtblas_buf_alloc(ctx, bytes128);
    crtblas_buf_t *qB = crtblas_buf_alloc(ctx, bytes128);
    crtblas_buf_t *qC = crtblas_buf_alloc(ctx, bytes128);
    CHECK(qA && qB && qC);
    crtblas_f128_t one = f128_from_double(1.0), two = f128_from_double(2.0), zero = f128_from_double(0.0);
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, one, qA, N, qB, N, one, qC, N, nullptr) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, two, qA, N, qB, N, zero, qC, N, nullptr) == CRTBLAS_ERR_INVALID_ARG);
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, one, qA, N, qB, N, zero, qA, N, nullptr) == CRTBLAS_ERR_INVALID_ARG);

    // FP128 alpha == 0, beta == 0 zeros C without touching A, B
    std::vector<crtblas_f128_t> qvals(N * N, one), qout(N * N, one);
    CHECK(crtblas_buf_upload(ctx, qC, 0, qvals.data(), bytes128) == CRTBLAS_OK);
    CHECK(crtblas_qgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, zero, qA, N, qB, N, zero, qC, N, nullptr) == CRTBLAS_OK);
    CHECK(crtblas_buf_download(ctx, qC, 0, qout.data(), bytes128) == CRTBLAS_OK);
    for (const auto &v : qout) CHECK(v.lo == 0 && v.hi == 0);

    crtblas_buf_free(ctx, qA);
    crtblas_buf_free(ctx, qB);
    crtblas_buf_free(ctx, qC);
    crtblas_buf_free(ctx, dA);
    crtblas_buf_free(ctx, dB);
    crtblas_buf_free(ctx, dC);
    std::printf("  PASS aliasing, alpha/beta, NaN & accuracy-mode guards\n");
}

// Cyclic Jacobi method with the contract of fp128_eigen::eigh_fp64, so that this test needs no LAPACK.
static bool jacobi(int n, std::vector<double> &a, std::vector<double> &w) {
    std::vector<double> v(a.size(), 0.0);
    for (int i = 0; i < n; ++i) v[n * i + i] = 1.0;
    for (int sweep = 0; sweep < 30; ++sweep) {
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                if (a[n * p + q] == 0.0) continue;
                const double theta = (a[n * q + q] - a[n * p + p]) / (2.0 * a[n * p + q]);
                const double t = std::copysign(1.0, theta) / (std::fabs(theta) + std::hypot(theta, 1.0));
                const double c = 1.0 / std::hypot(t, 1.0), s = t * c;
                auto rotate = [&](double &x, double &y) {
                    const double x0 = x;
                    x = c * x0 - s * y;
                    y = s * x0 + c * y;
                };
                for (int k = 0; k < n; ++k) rotate(a[n * k + p], a[n * k + q]);
                for (int k = 0; k < n; ++k) rotate(a[n * p + k], a[n * q + k]);
                for (int k = 0; k < n; ++k) rotate(v[n * p + k], v[n * q + k]);
            }
        }
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return a[n * i + i] < a[n * j + j]; });
    std::vector<double> sorted;
    w.clear();
    for (int i : order) {
        w.push_back(a[n * i + i]);
        sorted.insert(sorted.end(), v.begin() + n * i, v.begin() + n * (i + 1));
    }
    a = sorted;
    return true;
}

static void test_eigensolver_falls_back_to_host(crtblas_ctx_t *ctx) {
    // Eigenvalues 1 + k * 1e-20 form one group, large enough for its product to run on the GPU.
    // A = H D H with a Householder reflection H.
    const int n = 40;
    std::vector<__float128> d(n), u(n), Hd(n * n), A(n * n, 0), w(n), Z(n * n);
    __float128 uu = 0;
    for (int i = 0; i < n; ++i) {
        d[i] = 1 + i * 1e-20Q;
        u[i] = 1 + i % 7;
        uu += u[i] * u[i];
    }
    auto H = [&](int i, int j) { return (i == j) - 2 * u[i] * u[j] / uu; };
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            for (int k = 0; k < n; ++k) A[n * i + j] += H(i, k) * d[k] * H(k, j);
            A[n * j + i] = A[n * i + j];
        }
    }
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    auto solve = [&](int fail_at, bool tight) {
        fault::fail_at = fail_at;
        fault::tight = tight;
        fault::device_ops = 0;
        CHECK(fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data(), nullptr, false, jacobi) ==
              fp128_eigen::Status::Ok);
        CHECK(fault::live == 0);
        for (int i = 0; i < n; ++i) CHECK(fp128_eigen::magnitude(w[i] - d[i]) < 1e-31Q);
    };
    solve(-1, false);
    const int ops = fault::device_ops;
    CHECK(ops > 20); // the resident path was used, for several steps
    solve(-1, true);
    CHECK(fault::device_ops > 1 && fault::device_ops < ops);
    for (int i = 0; i < ops; ++i) solve(i, false);
    std::printf("  PASS eigensolver falls back to the host path after each of %d device operations\n", ops);
}

int main(int argc, char **argv) {
    const char *dev = (argc > 1) ? argv[1] : nullptr;
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open device '%s'\n", dev ? dev : "auto");
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("=== GPU-Resident Buffer Suite on [%u] %s (CoopMat=%d) ===\n",
                info->index, info->name, info->has_coop_matrix);

    test_lifecycle_and_bounds(ctx, dev);
    test_dgemm_dev_layouts_and_strides(ctx);
    test_qgemm_dev_layouts_and_chain(ctx);
    test_edge_and_accuracy_guards(ctx);
    test_eigensolver_falls_back_to_host(ctx);

    crtblas_destroy(ctx);
    std::printf("ALL GPU-RESIDENT BUFFER TESTS PASS!\n");
    return 0;
}
