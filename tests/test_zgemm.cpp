// Verification & benchmark CLI for crtblas_zgemm (complex FP64 / complex128 GEMM).
// Tests all 18 (layout x {N, T, C} x {N, T, C}) combinations with non-contiguous strides & canaries,
// real/imaginary scale-mismatch stability, BLAS alpha==0 / beta==0 NaN semantics, and accuracy modes.

#include "crtblas.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static void die(const char *msg, int line) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
}
#define CHECK(cond) do { if (!(cond)) die(#cond, __LINE__); } while (0)

static std::complex<long double> to_cld(crtblas_c128_t z) {
    return {static_cast<long double>(z.re), static_cast<long double>(z.im)};
}

static void test_all_18_layouts(crtblas_ctx_t *ctx) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);

    const int64_t M = 31, N = 27, K = 35;
    const crtblas_c128_t canary{-777.25, 555.75};
    const crtblas_trans_t trans_list[3] = {CRTBLAS_NO_TRANS, CRTBLAS_TRANS, CRTBLAS_CONJ_TRANS};

    for (int lay = 0; lay < 2; ++lay) {
        crtblas_layout_t layout = lay ? CRTBLAS_COL_MAJOR : CRTBLAS_ROW_MAJOR;
        for (int tai = 0; tai < 3; ++tai) {
            for (int tbi = 0; tbi < 3; ++tbi) {
                crtblas_trans_t ta = trans_list[tai];
                crtblas_trans_t tb = trans_list[tbi];
                bool ta_t = (ta != CRTBLAS_NO_TRANS);
                bool tb_t = (tb != CRTBLAS_NO_TRANS);
                bool conj_a = (ta == CRTBLAS_CONJ_TRANS);
                bool conj_b = (tb == CRTBLAS_CONJ_TRANS);

                int64_t a_out = (lay == 0) ? (ta_t ? K : M) : (ta_t ? M : K);
                int64_t a_in  = (lay == 0) ? (ta_t ? M : K) : (ta_t ? K : M);
                int64_t b_out = (lay == 0) ? (tb_t ? N : K) : (tb_t ? K : N);
                int64_t b_in  = (lay == 0) ? (tb_t ? K : N) : (tb_t ? N : K);
                int64_t c_out = (lay == 0) ? M : N;
                int64_t c_in  = (lay == 0) ? N : M;

                int64_t lda = a_in + 4;
                int64_t ldb = b_in + 6;
                int64_t ldc = c_in + 5;

                std::vector<crtblas_c128_t> A(static_cast<size_t>(a_out * lda), canary);
                std::vector<crtblas_c128_t> B(static_cast<size_t>(b_out * ldb), canary);
                std::vector<crtblas_c128_t> C(static_cast<size_t>(c_out * ldc), canary);
                std::vector<crtblas_c128_t> C0;

                for (int64_t i = 0; i < a_out; ++i)
                    for (int64_t j = 0; j < a_in; ++j) A[i * lda + j] = {dist(rng), dist(rng)};
                for (int64_t i = 0; i < b_out; ++i)
                    for (int64_t j = 0; j < b_in; ++j) B[i * ldb + j] = {dist(rng), dist(rng)};
                for (int64_t i = 0; i < c_out; ++i)
                    for (int64_t j = 0; j < c_in; ++j) C[i * ldc + j] = {dist(rng), dist(rng)};
                C0 = C;

                const crtblas_c128_t alpha{-1.25, 0.75};
                const crtblas_c128_t beta{0.5, -0.375};

                CHECK(crtblas_zgemm(ctx, layout, ta, tb, M, N, K,
                                    alpha, A.data(), lda, B.data(), ldb,
                                    beta, C.data(), ldc, nullptr) == CRTBLAS_OK);

                // Verify against high-precision long double reference
                auto getA = [&](int64_t m, int64_t k) {
                    int64_t idx = (lay == 0) ? (ta_t ? k * lda + m : m * lda + k)
                                             : (ta_t ? m * lda + k : k * lda + m);
                    auto z = to_cld(A[idx]);
                    return conj_a ? std::conj(z) : z;
                };
                auto getB = [&](int64_t k, int64_t n) {
                    int64_t idx = (lay == 0) ? (tb_t ? n * ldb + k : k * ldb + n)
                                             : (tb_t ? k * ldb + n : n * ldb + k);
                    auto z = to_cld(B[idx]);
                    return conj_b ? std::conj(z) : z;
                };

                double max_err = 0.0;
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        std::complex<long double> acc(0.0L, 0.0L);
                        for (int64_t k = 0; k < K; ++k) acc += getA(m, k) * getB(k, n);
                        int64_t cidx = (lay == 0) ? (m * ldc + n) : (n * ldc + m);
                        auto want = to_cld(alpha) * acc + to_cld(beta) * to_cld(C0[cidx]);
                        auto got = to_cld(C[cidx]);
                        double err = static_cast<double>(std::abs(got - want));
                        if (err > max_err) max_err = err;
                    }
                }
                CHECK(max_err < 1e-12);

                // Verify padding canaries untouched
                for (int64_t i = 0; i < c_out; ++i) {
                    for (int64_t j = c_in; j < ldc; ++j) {
                        CHECK(C[i * ldc + j].re == canary.re && C[i * ldc + j].im == canary.im);
                    }
                }
            }
        }
    }
    std::printf("  PASS all 18 (layout x {N, T, C} x {N, T, C}) with non-contiguous strides & canaries\n");
}

static void test_scale_mismatch_and_guards(crtblas_ctx_t *ctx) {
    // 1. Scale mismatch between real (O(1)) and imaginary (O(1e-10)) parts:
    //    4-GEMM keeps full precision in the small imaginary part (where Gauss 3-GEMM loses 10 digits).
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    const int64_t N = 24;
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> dist(0.5, 1.5);
    std::vector<crtblas_c128_t> A(N * N), B(N * N), C(N * N);
    for (int64_t i = 0; i < N * N; ++i) {
        A[i] = {dist(rng), dist(rng) * 1e-10};
        B[i] = {dist(rng), dist(rng) * 1e-10};
    }
    crtblas_c128_t one{1.0, 0.0}, zero{0.0, 0.0};
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, one, A.data(), N, B.data(), N, zero, C.data(), N, nullptr) == CRTBLAS_OK);
    double max_im_rel = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            std::complex<long double> acc(0.0L, 0.0L);
            for (int64_t k = 0; k < N; ++k) acc += to_cld(A[i * N + k]) * to_cld(B[k * N + j]);
            double rel = static_cast<double>(std::fabs(static_cast<long double>(C[i * N + j].im) - acc.imag()) /
                                             std::fabs(acc.imag()));
            if (rel > max_im_rel) max_im_rel = rel;
        }
    }
    CHECK(max_im_rel < 1e-14);

    // 2. alpha == (0, 0) with NaNs in A, B + beta == (0, 0) with NaNs in C
    double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<crtblas_c128_t> Anan(N * N, {qnan, qnan}), Cnan(N * N, {qnan, qnan});
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, zero, Anan.data(), N, Anan.data(), N, zero, Cnan.data(), N, nullptr) == CRTBLAS_OK);
    for (const auto &z : Cnan) CHECK(z.re == 0.0 && z.im == 0.0);

    // alpha == (0, 0), beta == (0, 2) rotates & scales C
    std::vector<crtblas_c128_t> Crot(N * N, {3.0, -4.0});
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, zero, Anan.data(), N, Anan.data(), N, {0.0, 2.0}, Crot.data(), N, nullptr) == CRTBLAS_OK);
    for (const auto &z : Crot) CHECK(z.re == 8.0 && z.im == 6.0);

    // beta == (0, 0) with NaNs in C and alpha == (1, 0) must overwrite C cleanly
    std::fill(Cnan.begin(), Cnan.end(), crtblas_c128_t{qnan, qnan});
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, one, A.data(), N, B.data(), N, zero, Cnan.data(), N, nullptr) == CRTBLAS_OK);
    for (const auto &z : Cnan) CHECK(std::isfinite(z.re) && std::isfinite(z.im));

    // 3. NaN in imaginary part only -> CRTBLAS_ERR_FALLBACK, host C untouched
    auto Abad = A;
    Abad[3].im = qnan;
    std::vector<crtblas_c128_t> Ckeep(N * N, {12.5, -7.25});
    crtblas_timing_t t{};
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, one, Abad.data(), N, B.data(), N, zero, Ckeep.data(), N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_NONFINITE) != 0);
    for (const auto &z : Ckeep) CHECK(z.re == 12.5 && z.im == -7.25);

    // 4. Wide spread in imaginary part in ACCURATE & STRICT -> fallback, host C untouched
    std::vector<crtblas_c128_t> Awide(N * N, {0.0, 0.0}), Eye(N * N, {0.0, 0.0});
    for (int64_t i = 0; i < N; ++i) { Awide[i * N + i] = {1.0, 1.0}; Eye[i * N + i] = {1.0, 0.0}; }
    Awide[1].im = std::ldexp(1.0, -30) + std::ldexp(1.0, -56);
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, one, Awide.data(), N, Eye.data(), N, zero, Ckeep.data(), N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_SPREAD) != 0);
    for (const auto &z : Ckeep) CHECK(z.re == 12.5 && z.im == -7.25);
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_STRICT);
    CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                        N, N, N, one, Awide.data(), N, Eye.data(), N, zero, Ckeep.data(), N, &t) == CRTBLAS_ERR_FALLBACK);
    CHECK((t.flags & CRTBLAS_FLAG_TRUNCATED) != 0);
    for (const auto &z : Ckeep) CHECK(z.re == 12.5 && z.im == -7.25);

    std::printf("  PASS real/imag scale mismatch (im_rel=%.2e), BLAS NaN semantics & accuracy fallback guards\n", max_im_rel);
}

static void run_bench(crtblas_ctx_t *ctx, int iters, const std::vector<int64_t> &sizes) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    const auto *info = crtblas_device_info(ctx);
    std::printf("\n=== ZGEMM (Complex FP64) Benchmark [%u] %s (CoopMat=%d) ===\n",
                info->index, info->name, info->has_coop_matrix);
    std::printf("%-6s | %10s %10s | %10s %10s | %s\n",
                "N", "GPU(ms)", "GPU GFLOP", "E2E(ms)", "E2E GFLOP", "Stages(split/gemm/crt ms)");
    std::printf("-------+-----------------------+-----------------------+--------------------------\n");
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    crtblas_c128_t one{1.0, 0.0}, zero{0.0, 0.0};

    for (int64_t N : sizes) {
        std::vector<crtblas_c128_t> A(N * N), B(N * N), C(N * N);
        for (int64_t i = 0; i < N * N; ++i) {
            A[i] = {dist(rng), dist(rng)};
            B[i] = {dist(rng), dist(rng)};
        }
        // Warmup
        CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                            N, N, N, one, A.data(), N, B.data(), N, zero, C.data(), N, nullptr) == CRTBLAS_OK);
        std::vector<double> gpu_ms, wall_ms;
        crtblas_timing_t last{};
        for (int it = 0; it < iters; ++it) {
            crtblas_timing_t t{};
            CHECK(crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                                N, N, N, one, A.data(), N, B.data(), N, zero, C.data(), N, &t) == CRTBLAS_OK);
            gpu_ms.push_back(t.total_gpu_ms);
            wall_ms.push_back(t.total_wall_ms);
            last = t;
        }
        std::sort(gpu_ms.begin(), gpu_ms.end());
        std::sort(wall_ms.begin(), wall_ms.end());
        double g = gpu_ms[gpu_ms.size() / 2];
        double w = wall_ms[wall_ms.size() / 2];
        double gflops = 8.0 * static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N) * 1e-9;
        std::printf("%-6lld | %10.3f %10.1f | %10.3f %10.1f | %.2f / %.2f / %.2f\n",
                    static_cast<long long>(N), g, gflops / (g * 1e-3), w, gflops / (w * 1e-3),
                    last.split_ms, last.gemm_ms, last.reconstruct_ms);
    }
}

int main(int argc, char **argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        const char *dev = (argc > 2) ? argv[2] : nullptr;
        int iters = (argc > 3) ? std::atoi(argv[3]) : 5;
        std::vector<int64_t> sizes;
        for (int i = 4; i < argc; ++i) sizes.push_back(std::atoll(argv[i]));
        if (sizes.empty()) sizes = {512, 1024, 2048};
        crtblas_ctx_t *ctx = crtblas_create(dev);
        if (!ctx) {
            std::fprintf(stderr, "Failed to open device '%s'\n", dev ? dev : "auto");
            return 1;
        }
        run_bench(ctx, iters, sizes);
        crtblas_destroy(ctx);
        return 0;
    }

    const char *dev = (argc > 1) ? argv[1] : nullptr;
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open device '%s'\n", dev ? dev : "auto");
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("=== ZGEMM Suite on [%u] %s (CoopMat=%d) ===\n",
                info->index, info->name, info->has_coop_matrix);

    test_all_18_layouts(ctx);
    test_scale_mismatch_and_guards(ctx);

    crtblas_destroy(ctx);
    std::printf("ALL ZGEMM TESTS PASS!\n");
    return 0;
}
