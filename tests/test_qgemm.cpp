#include "crtblas.h"

#include <quadmath.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static __float128 to_q(crtblas_f128_t x) {
    __float128 q{};
    std::memcpy(&q, &x, sizeof(q));
    return q;
}

static crtblas_f128_t from_q(__float128 q) {
    crtblas_f128_t x{};
    std::memcpy(&x, &q, sizeof(x));
    return x;
}

static bool f128_bits_eq(crtblas_f128_t a, crtblas_f128_t b) {
    return a.lo == b.lo && a.hi == b.hi;
}

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void save_bin(const std::string &path, const void *data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
}

static void load_bin(const std::string &path, void *data, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char *>(data), static_cast<std::streamsize>(bytes));
}

static void cpu_qgemm_omp(int64_t M, int64_t N, int64_t K,
                          const crtblas_f128_t *A, const crtblas_f128_t *B,
                          crtblas_f128_t *C) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            __float128 acc = 0.0Q;
            for (int64_t k = 0; k < K; ++k) {
                acc += to_q(A[i * K + k]) * to_q(B[k * N + j]);
            }
            C[i * N + j] = from_q(acc);
        }
    }
}

static int run_verify_edge(const char *dev) {
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open device '%s'\n", dev);
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("=== FP128 Edge Suite on [%u] %s (CoopMat=%d) ===\n",
                info->index, info->name, info->has_coop_matrix);

    const crtblas_f128_t one  = from_q(1.0Q);
    const crtblas_f128_t zero = from_q(0.0Q);

    // 1. Catastrophic FP64 cancellation: (10^16 + pi) - 10^16 = pi
    // In FP64, 1e16 + pi loses ALL 16 decimal digits of pi (leaves ~0 or garbage)!
    // In FP128 (34 digits), crtblas_qgemm recovers pi to >17 decimal digits!
    {
        __float128 big_q = 1e16Q;
        __float128 pi_q  = 3.141592653589793238462643383279502884Q;
        crtblas_f128_t A[3] = {from_q(big_q), from_q(pi_q), from_q(-big_q)};
        crtblas_f128_t B[3] = {one, one, one};
        crtblas_f128_t C[1] = {zero};

        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 3, one, A, 3, B, 1, zero, C, 1, nullptr);
        CHECK(rc == CRTBLAS_OK, "catastrophic cancellation failed rc=%d", (int)rc);

        // Compare FP64 vs FP128 error
        double fp64_res = (1e16 + 3.14159265358979323846) - 1e16;
        double fp64_rel = std::abs(fp64_res - 3.14159265358979323846) / 3.14159265358979323846;
        __float128 got_q = to_q(C[0]);
        double f128_rel = static_cast<double>(fabsq(got_q - pi_q) / pi_q);
        CHECK(f128_rel < 1e-18, "FP128 cancellation rel_err too high: %.3e", f128_rel);
        std::printf("  PASS catastrophic cancellation (1e16 + pi - 1e16): FP64 rel_err=%.2e vs crtblas_f128 rel_err=%.2e\n",
                    fp64_rel, f128_rel);
    }

    // 2. Subnormal binary128 inputs (2^-16494, max subnormal), extreme exponents (2^+/-16000), overflow -> Inf
    {
        crtblas_f128_t min_sub{1ull, 0ull};                             // 2^-16494
        crtblas_f128_t max_sub{0xFFFFFFFFFFFFFFFFull, 0x0000FFFFFFFFFFFFull};
        crtblas_f128_t big  = from_q(ldexpq(1.0Q, 16000));
        crtblas_f128_t tiny = from_q(ldexpq(1.0Q, -16000));

        crtblas_f128_t A[4] = {min_sub, max_sub, big, from_q(-to_q(big))};
        crtblas_f128_t B[4] = {from_q(4.0Q), from_q(0.5Q), tiny, big};
        crtblas_f128_t C[16] = {};
        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            4, 4, 1, one, A, 1, B, 4, zero, C, 4, nullptr);
        CHECK(rc == CRTBLAS_OK, "subnormal/extreme f128 outer product failed rc=%d", (int)rc);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                __float128 exp_q = to_q(A[i]) * to_q(B[j]);
                crtblas_f128_t exp_b = from_q(exp_q);
                crtblas_f128_t got_b = C[i * 4 + j];
                if (exp_q == 0.0Q) {
                    CHECK(to_q(got_b) == 0.0Q, "expected 0 at (%d,%d)", i, j);
                } else {
                    CHECK(f128_bits_eq(got_b, exp_b),
                          "f128 bit mismatch at (%d,%d): got=(%016llx,%016llx) exp=(%016llx,%016llx)",
                          i, j, (unsigned long long)got_b.hi, (unsigned long long)got_b.lo,
                          (unsigned long long)exp_b.hi, (unsigned long long)exp_b.lo);
                }
            }
        }
        std::printf("  PASS binary128 subnormals (2^-16494), extremes (2^+/-16000), overflow -> +/-Inf\n");
    }

    // 3. Single-step binary128 subnormal midpoint RNE (proves zero double-rounding!)
    // Exact sum = (2^111 + 1 + 5/16) * 2^-16494 => must round DOWN to 2^111 + 1 (hi=0x0000800000000000, lo=1)
    {
        __float128 a0 = 1.0Q + ldexpq(1.0Q, -111);
        __float128 a1 = ldexpq(1.0Q, -113);
        __float128 a2 = ldexpq(1.0Q, -115);
        __float128 b  = ldexpq(1.0Q, -16383); // 2^-16383 = 2^111 * 2^-16494
        crtblas_f128_t A[3] = {from_q(a0), from_q(a1), from_q(a2)};
        crtblas_f128_t B[3] = {from_q(b), from_q(b), from_q(b)};
        crtblas_f128_t C[1] = {zero};
        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 3, one, A, 3, B, 1, zero, C, 1, nullptr);
        CHECK(rc == CRTBLAS_OK, "subnormal RNE failed");
        crtblas_f128_t exp_b{1ull, 0x0000800000000000ull};
        CHECK(f128_bits_eq(C[0], exp_b),
              "f128 subnormal double-rounding! got=(%016llx,%016llx) exp=(%016llx,%016llx)",
              (unsigned long long)C[0].hi, (unsigned long long)C[0].lo,
              (unsigned long long)exp_b.hi, (unsigned long long)exp_b.lo);
        std::printf("  PASS binary128 single-step subnormal RNE midpoint\n");
    }

    // 4. Partial tiles + col-major + TransA + alpha/beta + non-contiguous strides + canaries
    {
        std::mt19937_64 rng(777);
        std::uniform_int_distribution<int> idist(-9, 9);
        const int64_t M = 67, N = 53, K = 71;
        const int64_t lda = K + 5, ldb = K + 3, ldc = M + 7;
        crtblas_f128_t canary{0xDEADBEEFCAFEBABEull, 0x7FFF800000000001ull};

        std::vector<crtblas_f128_t> A(static_cast<size_t>(M * lda), canary); // col-major TransA -> M outer x K inner
        std::vector<crtblas_f128_t> B(static_cast<size_t>(N * ldb), canary); // col-major NoTrans -> N outer x K inner
        std::vector<crtblas_f128_t> C_gpu(static_cast<size_t>(N * ldc), canary);
        std::vector<crtblas_f128_t> C_ref(static_cast<size_t>(N * ldc), canary);

        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k) A[static_cast<size_t>(i * lda + k)] = from_q(static_cast<__float128>(idist(rng)));
        for (int64_t j = 0; j < N; ++j)
            for (int64_t k = 0; k < K; ++k) B[static_cast<size_t>(j * ldb + k)] = from_q(static_cast<__float128>(idist(rng)));
        for (int64_t j = 0; j < N; ++j)
            for (int64_t i = 0; i < M; ++i) {
                auto v = from_q(static_cast<__float128>(idist(rng)));
                C_gpu[static_cast<size_t>(j * ldc + i)] = v;
                C_ref[static_cast<size_t>(j * ldc + i)] = v;
            }

        __float128 aq = -2.5Q, bq = 0.5Q;
        for (int64_t j = 0; j < N; ++j) {
            for (int64_t i = 0; i < M; ++i) {
                __float128 s = 0.0Q;
                for (int64_t k = 0; k < K; ++k) {
                    s += to_q(A[static_cast<size_t>(i * lda + k)]) * to_q(B[static_cast<size_t>(j * ldb + k)]);
                }
                C_ref[static_cast<size_t>(j * ldc + i)] = from_q(aq * s + bq * to_q(C_ref[static_cast<size_t>(j * ldc + i)]));
            }
        }

        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_COL_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS,
            M, N, K, from_q(aq), A.data(), lda, B.data(), ldb, from_q(bq), C_gpu.data(), ldc, nullptr);
        CHECK(rc == CRTBLAS_OK, "col-major transA stride f128 failed rc=%d", (int)rc);

        for (int64_t j = 0; j < N; ++j) {
            for (int64_t i = 0; i < ldc; ++i) {
                size_t idx = static_cast<size_t>(j * ldc + i);
                if (i < M) {
                    CHECK(f128_bits_eq(C_gpu[idx], C_ref[idx]), "stride f128 mismatch at (%lld,%lld)", (long long)i, (long long)j);
                } else {
                    CHECK(f128_bits_eq(C_gpu[idx], canary), "canary overwritten at (%lld,%lld)", (long long)i, (long long)j);
                }
            }
        }
        std::printf("  PASS partial tiles + col-major + TransA + alpha/beta + non-contiguous strides & canaries\n");
    }

    // 5. Limit guard (K=131072)
    {
        crtblas_f128_t d = one;
        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 131072, one, &d, 131072, &d, 1, zero, &d, 1, nullptr);
        CHECK(rc == CRTBLAS_ERR_FALLBACK, "K=131072 should return FALLBACK, got %d", (int)rc);
        std::printf("  PASS FP128 limit guards\n");
    }

    // Last K with P=120. Inputs just below one push |S|/M near its maximum on both sides.
    {
        constexpr int K = 5792;
        const __float128 x = nextafterq(1.0Q, 0.0Q);
        std::vector<crtblas_f128_t> A(2 * K, from_q(x)), B(K, from_q(x));
        std::fill(A.begin() + K, A.end(), from_q(-x));
        crtblas_f128_t C[2] = {};
        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 1, K, one, A.data(), K, B.data(), 1, zero, C, 1, nullptr);
        const __float128 expected = K - ldexpq(K, -112);
        CHECK(rc == CRTBLAS_OK && to_q(C[0]) == expected && to_q(C[1]) == -expected,
              "FP128 CRT quotient near scale limit (rc=%d)", (int)rc);
    }

    // 6. Reviewer FP128 adversarial counterexamples: spread=7 (exact) vs spread=8 (truncated -> STRICT fallback)
    {
        crtblas_timing_t t{};
        // Spread = 7 (within 7-bit headroom at P=120): A=[1, 2^-7 + 2^-119], B=[-2^-7, 1] => exact 2^-119 in STRICT!
        crtblas_f128_t A7[2] = {one, from_q(ldexpq(1.0Q, -7) + ldexpq(1.0Q, -119))};
        crtblas_f128_t B7[2] = {from_q(-ldexpq(1.0Q, -7)), one};
        crtblas_f128_t C7[1] = {zero};
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_STRICT);
        crtblas_status_t rc7 = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, one, A7, 2, B7, 1, zero, C7, 1, &t);
        CHECK(rc7 == CRTBLAS_OK && (t.flags & CRTBLAS_FLAG_TRUNCATED) == 0u &&
              f128_bits_eq(C7[0], from_q(ldexpq(1.0Q, -119))),
              "FP128 STRICT spread=7 failed: rc=%d flags=0x%x", (int)rc7, t.flags);

        // Spread = 8 (exceeds 7-bit headroom at P=120): A=[1, 2^-8 + 2^-120], B=[-2^-8, 1]
        crtblas_f128_t A8[2] = {one, from_q(ldexpq(1.0Q, -8) + ldexpq(1.0Q, -120))};
        crtblas_f128_t B8[2] = {from_q(-ldexpq(1.0Q, -8)), one};
        crtblas_f128_t C8[1] = {from_q(99.0Q)};
        crtblas_status_t rc8 = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, one, A8, 2, B8, 1, zero, C8, 1, &t);
        CHECK(rc8 == CRTBLAS_ERR_FALLBACK && (t.flags & CRTBLAS_FLAG_TRUNCATED) != 0u &&
              f128_bits_eq(C8[0], from_q(99.0Q)),
              "FP128 STRICT spread=8 must trigger fallback: rc=%d flags=0x%x", (int)rc8, t.flags);

        // FAST mode runs and reports CRTBLAS_FLAG_TRUNCATED (0x4)
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
        rc8 = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, one, A8, 2, B8, 1, zero, C8, 1, &t);
        CHECK(rc8 == CRTBLAS_OK && (t.flags & CRTBLAS_FLAG_TRUNCATED) != 0u,
              "FP128 FAST spread=8 must report CRTBLAS_FLAG_TRUNCATED");
        std::printf("  PASS FP128 reviewer counterexamples (spread=7 exact in STRICT, spread=8 triggers STRICT fallback)\n");
    }

    crtblas_destroy(ctx);
    std::printf("ALL FP128 EDGE TESTS PASS!\n");
    return 0;
}

static int run_verify_file(const char *dev, const std::string &dir, int64_t M, int64_t N, int64_t K) {
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) return 1;
    std::vector<crtblas_f128_t> A(static_cast<size_t>(M * K));
    std::vector<crtblas_f128_t> B(static_cast<size_t>(K * N));
    std::vector<crtblas_f128_t> C(static_cast<size_t>(M * N));
    std::vector<int32_t> sums(static_cast<size_t>(34 * M * N));

    load_bin(dir + "/A.f128", A.data(), A.size() * sizeof(crtblas_f128_t));
    load_bin(dir + "/B.f128", B.data(), B.size() * sizeof(crtblas_f128_t));

    crtblas_timing_t t{};
    crtblas_status_t rc = crtblas_qgemm_debug_sums(ctx, M, N, K, A.data(), B.data(), sums.data(), C.data(), &t);
    if (rc != CRTBLAS_OK) {
        std::fprintf(stderr, "crtblas_qgemm_debug_sums failed rc=%d\n", (int)rc);
        crtblas_destroy(ctx);
        return 2;
    }
    save_bin(dir + "/C_gpu.f128", C.data(), C.size() * sizeof(crtblas_f128_t));
    save_bin(dir + "/sums_gpu.i32", sums.data(), sums.size() * sizeof(int32_t));
    const auto *info = crtblas_device_info(ctx);
    std::printf("Verify FP128 [%u] %s (%lldx%lldx%lld): GPU=%.3fms (split=%.3f gemm=%.3f crt=%.3f)\n",
                info->index, info->name, (long long)M, (long long)N, (long long)K,
                t.total_gpu_ms, t.split_ms, t.gemm_ms, t.reconstruct_ms);
    crtblas_destroy(ctx);
    return 0;
}

// Median time of up to five whole calls, including the transfers
static double median_e2e_ms(crtblas_ctx_t *ctx, int64_t N, const std::vector<crtblas_f128_t> &A,
                            const std::vector<crtblas_f128_t> &B, std::vector<crtblas_f128_t> &C, int iters) {
    std::vector<double> samples;
    for (int i = 0; i < std::max(1, std::min(iters, 5)); ++i) {
        crtblas_timing_t t{};
        crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, N, from_q(1.0Q), A.data(), N,
                      B.data(), N, from_q(0.0Q), C.data(), N, &t);
        samples.push_back(t.total_wall_ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static int run_bench(const char *dev, const std::vector<int64_t> &sizes, int iters, bool bench_cpu) {
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open device '%s'\n", dev);
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    int nthreads = omp_get_max_threads();
    std::printf("\n=== FP128 (Quad Precision) Benchmark [%u] %s (CoopMat=%d) vs CPU __float128 (%d threads) ===\n",
                info->index, info->name, info->has_coop_matrix, nthreads);
    std::printf("%-6s | %-11s %-9s | %-11s %-10s | %-9s | %-10s | %-25s\n",
                "N", "CPU(ms)", "CPU GFLOP", "GPU(ms)", "GPU GFLOP", "vs CPU", "E2E(ms)", "Stages(split/gemm/crt ms)");
    std::printf("-------+-----------------------+------------------------+-----------+------------+--------------------------\n");
    std::fflush(stdout);

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);

    for (int64_t N : sizes) {
        int64_t M = N, K = N;
        std::vector<crtblas_f128_t> A(static_cast<size_t>(M * K));
        std::vector<crtblas_f128_t> B(static_cast<size_t>(K * N));
        std::vector<crtblas_f128_t> C_gpu(static_cast<size_t>(M * N));
        // Populate full 113-bit FP128 inputs (two independent doubles combined!)
        for (auto &v : A) v = from_q(static_cast<__float128>(udist(rng)) + static_cast<__float128>(udist(rng)) * 1e-17Q);
        for (auto &v : B) v = from_q(static_cast<__float128>(udist(rng)) + static_cast<__float128>(udist(rng)) * 1e-17Q);

        double gflops_work = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) * 1e-9;

        // CPU __float128 baseline (measured up to N=512; extrapolated or skipped for larger to stay fast)
        double cpu_ms = -1.0, cpu_gf = -1.0;
        double max_rel_vs_cpu = -1.0;
        if (bench_cpu && N <= 512) {
            std::vector<crtblas_f128_t> C_cpu(static_cast<size_t>(M * N));
            auto t0 = std::chrono::steady_clock::now();
            cpu_qgemm_omp(M, N, K, A.data(), B.data(), C_cpu.data());
            auto t1 = std::chrono::steady_clock::now();
            cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            cpu_gf = gflops_work / (cpu_ms * 1e-3);

            // Check accuracy after GPU run below
            double gpu_ms = 0.0;
            crtblas_timing_t t{};
            int n_iters = (N >= 2048) ? std::min(iters, 5) : iters;
            crtblas_bench_qgemm_resident(ctx, M, N, K, A.data(), B.data(), C_gpu.data(), 1, n_iters, &gpu_ms, &t);

            __float128 worst = 0.0Q;
            for (size_t i = 0; i < C_gpu.size(); ++i) {
                __float128 d = fabsq(to_q(C_gpu[i]) - to_q(C_cpu[i]));
                if (d > worst) worst = d;
            }
            max_rel_vs_cpu = static_cast<double>(worst);

            const double e2e_ms = median_e2e_ms(ctx, N, A, B, C_gpu, n_iters);
            double gpu_gf = gflops_work / (gpu_ms * 1e-3);
            std::printf("%-6lld | %11.2f %9.2f | %11.3f %10.1f | %8.1fx | %10.3f | %.2f / %.2f / %.2f (err=%.1e)\n",
                        (long long)N, cpu_ms, cpu_gf, gpu_ms, gpu_gf, cpu_ms / gpu_ms, e2e_ms,
                        t.split_ms, t.gemm_ms, t.reconstruct_ms, max_rel_vs_cpu);
        } else {
            double gpu_ms = 0.0;
            crtblas_timing_t t{};
            int n_iters = (N >= 2048) ? std::min(iters, 5) : iters;
            crtblas_bench_qgemm_resident(ctx, M, N, K, A.data(), B.data(), C_gpu.data(), 1, n_iters, &gpu_ms, &t);

            const double e2e_ms = median_e2e_ms(ctx, N, A, B, C_gpu, n_iters);
            double gpu_gf = gflops_work / (gpu_ms * 1e-3);
            std::printf("%-6lld | %11s %9s | %11.3f %10.1f | %9s | %10.3f | %.2f / %.2f / %.2f\n",
                        (long long)N, "-", "-", gpu_ms, gpu_gf, "-", e2e_ms,
                        t.split_ms, t.gemm_ms, t.reconstruct_ms);
        }
        std::fflush(stdout);
    }

    crtblas_destroy(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || std::strcmp(argv[1], "--verify-edge") == 0) {
        const char *dev = (argc >= 3) ? argv[2] : "";
        return run_verify_edge(dev);
    }
    if (std::strcmp(argv[1], "--verify-file") == 0) {
        if (argc < 7) return 1;
        return run_verify_file(argv[2], argv[3], std::atoll(argv[4]), std::atoll(argv[5]), std::atoll(argv[6]));
    }
    if (std::strcmp(argv[1], "--bench") == 0) {
        const char *dev = (argc >= 3) ? argv[2] : "";
        int iters = (argc >= 4) ? std::atoi(argv[3]) : 7;
        std::vector<int64_t> sizes = {128, 256, 512, 1024, 2048};
        if (argc >= 5) {
            sizes.clear();
            for (int i = 4; i < argc; ++i) sizes.push_back(std::atoll(argv[i]));
        }
        return run_bench(dev, sizes, iters, true);
    }
    return 1;
}
