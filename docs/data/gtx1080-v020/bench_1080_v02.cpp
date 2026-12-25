#include "crtblas.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void fill_rand(std::vector<double> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto &x : v) x = dist(rng);
}

static void fill_rand_c(std::vector<crtblas_c128_t> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto &x : v) { x.re = dist(rng); x.im = dist(rng); }
}

static void bench_dsyrk(crtblas_ctx_t *ctx, const char *label, int64_t N, int64_t K, crtblas_accuracy_t mode, int iters) {
    crtblas_set_accuracy(ctx, mode);
    std::vector<double> A(static_cast<size_t>(K) * N), C(static_cast<size_t>(N) * N, 0.0);
    fill_rand(A, 1234);
    crtblas_timing_t t{};
    // Warmup
    crtblas_status_t rc = crtblas_dsyrk(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_UPPER, CRTBLAS_TRANS, N, K, 1.0, A.data(), N, 0.0, C.data(), N, &t);
    if (rc != CRTBLAS_OK) {
        std::printf("  %-36s rc=%d flags=0x%x spread=%u\n", label, (int)rc, t.flags, t.max_spread);
        return;
    }
    std::vector<double> wall, gpu;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rc = crtblas_dsyrk(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_UPPER, CRTBLAS_TRANS, N, K, 1.0, A.data(), N, 0.0, C.data(), N, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) { std::printf("  %-36s FAIL rc=%d\n", label, (int)rc); return; }
        wall.push_back(ms);
        gpu.push_back(t.total_gpu_ms);
    }
    double sym_flops = static_cast<double>(N) * N * K; // N^2 * K for symmetric rank-k (or 2*N^2*K equivalent DGEMM)
    double w_ms = median(wall), g_ms = median(gpu);
    std::printf("  %-36s wall=%7.2f ms | gpu=%7.2f ms | sym=%6.1f GF | dgemm_eq=%6.1f GF | flags=0x%x spread=%u\n",
                label, w_ms, g_ms, sym_flops / (w_ms * 1e6), (2.0 * sym_flops) / (w_ms * 1e6), t.flags, t.max_spread);
}

static void bench_dgemm_self(crtblas_ctx_t *ctx, const char *label, int64_t N, int64_t K, crtblas_accuracy_t mode, int iters) {
    crtblas_set_accuracy(ctx, mode);
    std::vector<double> A(static_cast<size_t>(N) * K), C(static_cast<size_t>(N) * N, 0.0);
    fill_rand(A, 5678);
    crtblas_timing_t t{};
    crtblas_status_t rc = crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, N, N, K, 1.0, A.data(), K, A.data(), K, 0.0, C.data(), N, &t);
    if (rc != CRTBLAS_OK) {
        std::printf("  %-36s rc=%d flags=0x%x spread=%u\n", label, (int)rc, t.flags, t.max_spread);
        return;
    }
    std::vector<double> wall, gpu;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rc = crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, N, N, K, 1.0, A.data(), K, A.data(), K, 0.0, C.data(), N, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) { std::printf("  %-36s FAIL rc=%d\n", label, (int)rc); return; }
        wall.push_back(ms);
        gpu.push_back(t.total_gpu_ms);
    }
    double flops = 2.0 * static_cast<double>(N) * N * K;
    double w_ms = median(wall), g_ms = median(gpu);
    std::printf("  %-36s wall=%7.2f ms | gpu=%7.2f ms | eq_gf=%6.1f GF | gpu_eq=%6.1f GF | flags=0x%x spread=%u\n",
                label, w_ms, g_ms, flops / (w_ms * 1e6), flops / (g_ms * 1e6), t.flags, t.max_spread);
}

static void bench_dgemm_big(crtblas_ctx_t *ctx, const char *label, int64_t M, int64_t N, int64_t K, crtblas_accuracy_t mode, int iters) {
    crtblas_set_accuracy(ctx, mode);
    std::vector<double> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(K) * N), C(static_cast<size_t>(M) * N, 0.0);
    fill_rand(A, 9012);
    fill_rand(B, 3456);
    crtblas_timing_t t{};
    crtblas_status_t rc = crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C.data(), N, &t);
    if (rc != CRTBLAS_OK) {
        std::printf("  %-36s rc=%d flags=0x%x spread=%u\n", label, (int)rc, t.flags, t.max_spread);
        return;
    }
    std::vector<double> wall, gpu;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rc = crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C.data(), N, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) { std::printf("  %-36s FAIL rc=%d\n", label, (int)rc); return; }
        wall.push_back(ms);
        gpu.push_back(t.total_gpu_ms);
    }
    double flops = 2.0 * static_cast<double>(M) * N * K;
    double w_ms = median(wall), g_ms = median(gpu);
    std::printf("  %-36s wall=%7.2f ms | gpu=%7.2f ms | e2e=%6.1f GF | gpu=%6.1f GF | flags=0x%x spread=%u\n",
                label, w_ms, g_ms, flops / (w_ms * 1e6), flops / (g_ms * 1e6), t.flags, t.max_spread);
}

static void bench_zgemm_shape(crtblas_ctx_t *ctx, const char *label, int64_t M, int64_t N, int64_t K, crtblas_accuracy_t mode, int iters) {
    crtblas_set_accuracy(ctx, mode);
    std::vector<crtblas_c128_t> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(K) * N), C(static_cast<size_t>(M) * N, {0.0, 0.0});
    fill_rand_c(A, 777);
    fill_rand_c(B, 888);
    crtblas_timing_t t{};
    crtblas_c128_t one{1.0, 0.0}, zero{0.0, 0.0};
    crtblas_status_t rc = crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, one, A.data(), K, B.data(), N, zero, C.data(), N, &t);
    if (rc != CRTBLAS_OK) {
        std::printf("  %-36s rc=%d flags=0x%x spread=%u\n", label, (int)rc, t.flags, t.max_spread);
        return;
    }
    std::vector<double> wall, gpu;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rc = crtblas_zgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K, one, A.data(), K, B.data(), N, zero, C.data(), N, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) { std::printf("  %-36s FAIL rc=%d\n", label, (int)rc); return; }
        wall.push_back(ms);
        gpu.push_back(t.total_gpu_ms);
    }
    double flops = 8.0 * static_cast<double>(M) * N * K;
    double w_ms = median(wall), g_ms = median(gpu);
    std::printf("  %-36s wall=%7.2f ms | gpu=%7.2f ms | e2e=%6.1f GF | gpu=%6.1f GF | flags=0x%x spread=%u\n",
                label, w_ms, g_ms, flops / (w_ms * 1e6), flops / (g_ms * 1e6), t.flags, t.max_spread);
}

static void bench_resident_chain(crtblas_ctx_t *ctx, int64_t N, int steps) {
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::vector<double> A(static_cast<size_t>(N) * N), B(static_cast<size_t>(N) * N), C_host(static_cast<size_t>(N) * N, 0.0), C_dev(static_cast<size_t>(N) * N, 0.0);
    fill_rand(A, 11);
    fill_rand(B, 22);
    double s = 1.0 / std::sqrt(static_cast<double>(N));
    for (auto &x : A) x *= s;
    for (auto &x : B) x *= s;

    // Warmup
    crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, N, 1.0, A.data(), N, B.data(), N, 0.0, C_host.data(), N, nullptr);

    std::vector<double> cur = A, nxt(static_cast<size_t>(N) * N);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, N, 1.0, cur.data(), N, B.data(), N, 0.0, nxt.data(), N, nullptr);
        std::swap(cur, nxt);
    }
    double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    C_host = cur;

    size_t bytes = static_cast<size_t>(N) * N * sizeof(double);
    crtblas_buf_t *dA = crtblas_buf_alloc(ctx, bytes);
    crtblas_buf_t *dB = crtblas_buf_alloc(ctx, bytes);
    crtblas_buf_t *dC = crtblas_buf_alloc(ctx, bytes);
    crtblas_buf_upload(ctx, dA, 0, A.data(), bytes);
    crtblas_buf_upload(ctx, dB, 0, B.data(), bytes);
    crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, nullptr);

    auto t1 = std::chrono::steady_clock::now();
    crtblas_buf_upload(ctx, dA, 0, A.data(), bytes);
    crtblas_buf_upload(ctx, dB, 0, B.data(), bytes);
    crtblas_buf_t *pCur = dA, *pNxt = dC;
    for (int i = 0; i < steps; ++i) {
        crtblas_dgemm_dev(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, N, 1.0, pCur, N, dB, N, 0.0, pNxt, N, nullptr);
        std::swap(pCur, pNxt);
    }
    crtblas_buf_download(ctx, pCur, 0, C_dev.data(), bytes);
    double dev_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    crtblas_buf_free(ctx, dA);
    crtblas_buf_free(ctx, dB);
    crtblas_buf_free(ctx, dC);

    double max_diff = 0.0;
    for (size_t i = 0; i < C_host.size(); ++i) max_diff = std::max(max_diff, std::fabs(C_host[i] - C_dev[i]));
    double flops = steps * 2.0 * static_cast<double>(N) * N * N;
    std::printf("  %dx DGEMM %lldx%lld: host=%.2f ms (%.1f GF) | dev=%.2f ms (%.1f GF) | speedup=%.2fx | max_diff=%.2e\n",
                steps, (long long)N, (long long)N, host_ms, flops / (host_ms * 1e6),
                dev_ms, flops / (dev_ms * 1e6), host_ms / dev_ms, max_diff);
}

static void bench_accurate_noise(crtblas_ctx_t *ctx) {
    // Mimics wide exponent spread caused by tiny noise entries (e.g. 1e-22) alongside O(1) values
    const int64_t N = 1024, K = 1024;
    std::vector<double> A(static_cast<size_t>(N) * K), B(static_cast<size_t>(K) * N), C(static_cast<size_t>(N) * N, 0.0);
    fill_rand(A, 42);
    fill_rand(B, 43);
    for (int64_t i = 0; i < N; ++i) {
        A[i * K + 0] = 1e-22;
        B[0 * N + i] = 1e-22;
    }
    crtblas_timing_t t{};
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
    crtblas_status_t rc = crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, N, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C.data(), N, &t);
    std::printf("  ACCURATE w/ 1e-22 noise (spread=%u): rc=%d flags=0x%x wall=%.2f ms gpu=%.2f ms\n",
                t.max_spread, (int)rc, t.flags, t.total_wall_ms, t.total_gpu_ms);
}

int main(int argc, char **argv) {
    const char *dev = (argc > 1) ? argv[1] : "1080";
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) { std::fprintf(stderr, "Failed to open device %s\n", dev); return 1; }
    std::printf("=== v0.2.0 Benchmarks on [%u] %s (CoopMat=%d) ===\n",
                crtblas_device_info(ctx)->index, crtblas_device_info(ctx)->name,
                crtblas_device_info(ctx)->has_coop_matrix);

    std::printf("\n--- DSYRK & self-product DGEMM (docs/benchmarks.md 4c shapes) ---\n");
    bench_dsyrk(ctx, "DSYRK 2000x6000 (ACCURATE)", 2000, 6000, CRTBLAS_ACCURACY_ACCURATE, 5);
    bench_dsyrk(ctx, "DSYRK 2000x6000 (FAST)",     2000, 6000, CRTBLAS_ACCURACY_FAST, 5);
    bench_dsyrk(ctx, "DSYRK 4000x8000 (ACCURATE)", 4000, 8000, CRTBLAS_ACCURACY_ACCURATE, 5);
    bench_dsyrk(ctx, "DSYRK 4000x8000 (FAST)",     4000, 8000, CRTBLAS_ACCURACY_FAST, 5);
    bench_dgemm_self(ctx, "DGEMM A==B 4000x20000 (ACCURATE)", 4000, 20000, CRTBLAS_ACCURACY_ACCURATE, 3);
    bench_dgemm_self(ctx, "DGEMM A==B 4000x20000 (FAST)",     4000, 20000, CRTBLAS_ACCURACY_FAST, 3);

    std::printf("\n--- ZGEMM crystal RPA shape (docs/benchmarks.md 4c) ---\n");
    bench_zgemm_shape(ctx, "ZGEMM 1344x1344x6144 (ACCURATE)", 1344, 1344, 6144, CRTBLAS_ACCURACY_ACCURATE, 5);
    bench_zgemm_shape(ctx, "ZGEMM 1344x1344x6144 (FAST)",     1344, 1344, 6144, CRTBLAS_ACCURACY_FAST, 5);

    std::printf("\n--- Blocked large DGEMM (8192x8192x8192) ---\n");
    bench_dgemm_big(ctx, "DGEMM 8192x8192x8192 (ACCURATE)", 8192, 8192, 8192, CRTBLAS_ACCURACY_ACCURATE, 1);
    bench_dgemm_big(ctx, "DGEMM 8192x8192x8192 (FAST)",     8192, 8192, 8192, CRTBLAS_ACCURACY_FAST, 1);

    std::printf("\n--- GPU-resident DGEMM chain ---\n");
    bench_resident_chain(ctx, 2048, 10);

    std::printf("\n--- Result-checking ACCURATE mode (35e56b7) ---\n");
    bench_accurate_noise(ctx);

    crtblas_destroy(ctx);
    return 0;
}
