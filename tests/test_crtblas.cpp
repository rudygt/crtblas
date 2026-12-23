#include "crtblas.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static void print_devices() {
    crtblas_device_info_t devs[16];
    int n = crtblas_list_devices(devs, 16);
    std::printf("Found %d Vulkan devices:\n", n);
    for (int i = 0; i < n; ++i) {
        const auto &d = devs[i];
        const char *dtype = (d.device_type == 2) ? "Discrete"
                          : (d.device_type == 1) ? "Integrated"
                          : (d.device_type == 4) ? "CPU" : "Other";
        std::printf("  [%u] %-42s %-10s DP4A=%d/%d CoopMat=%d FP64=%d INT64=%d Subgrp=%u ShMem=%uB\n",
                    d.index, d.name, dtype,
                    d.has_dp4a_signed, d.has_dp4a_unsigned,
                    d.has_coop_matrix, d.has_fp64, d.has_int64,
                    d.subgroup_size, d.max_shared_mem);
    }
}

static void save_bin(const std::string &path, const void *data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
}

static void load_bin(const std::string &path, void *data, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char *>(data), static_cast<std::streamsize>(bytes));
}

static int run_verify_files(const char *dev, const std::string &dir, int64_t M, int64_t N, int64_t K) {
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create crtblas context for device '%s'\n", dev ? dev : "auto");
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("Verify [%u] %s: M=%lld N=%lld K=%lld\n",
                info->index, info->name,
                static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K));

    std::vector<double> A(static_cast<size_t>(M * K));
    std::vector<double> B(static_cast<size_t>(K * N));
    std::vector<double> C(static_cast<size_t>(M * N));
    std::vector<int32_t> sums(static_cast<size_t>(16 * M * N));

    load_bin(dir + "/A.f64", A.data(), A.size() * sizeof(double));
    load_bin(dir + "/B.f64", B.data(), B.size() * sizeof(double));

    crtblas_timing_t t{};
    crtblas_status_t rc = crtblas_dgemm_debug_sums(ctx, M, N, K, A.data(), B.data(), sums.data(), C.data(), &t);
    if (rc != CRTBLAS_OK) {
        std::fprintf(stderr, "crtblas_dgemm_debug_sums failed: rc=%d\n", static_cast<int>(rc));
        crtblas_destroy(ctx);
        return 2;
    }
    save_bin(dir + "/C_gpu.f64", C.data(), C.size() * sizeof(double));
    save_bin(dir + "/sums_gpu.i32", sums.data(), sums.size() * sizeof(int32_t));
    std::printf("  GPU=%.3fms (split=%.3f gemm=%.3f crt=%.3f) wall=%.3fms spread=%u\n",
                t.total_gpu_ms, t.split_ms, t.gemm_ms, t.reconstruct_ms, t.total_wall_ms, t.max_spread);

    // Also test layout/transpose/alpha/beta + safety guard on small non-square shape
    {
        const int64_t m = 73, n = 59, k = 131;
        std::mt19937_64 rng(12345);
        std::normal_distribution<double> dist(0.0, 1.0);
        std::vector<double> a_cm(static_cast<size_t>(k * m)); // A^T stored col-major -> op(A)=A^T is m x k
        std::vector<double> b_cm(static_cast<size_t>(k * n)); // B stored col-major (k x n)
        std::vector<double> c_cm(static_cast<size_t>(m * n));
        std::vector<double> c_ref(static_cast<size_t>(m * n));
        for (auto &v : a_cm) v = dist(rng);
        for (auto &v : b_cm) v = dist(rng);
        for (auto &v : c_cm) v = dist(rng);
        c_ref = c_cm;

        double alpha = -1.75, beta = 0.25;
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < m; ++i) {
                double s = 0.0;
                for (int64_t p = 0; p < k; ++p) {
                    // op(A) = A^T where A is k x m col-major => A[p, i] = a_cm[p + i * k]
                    s += a_cm[static_cast<size_t>(p + i * k)] * b_cm[static_cast<size_t>(p + j * k)];
                }
                c_ref[static_cast<size_t>(i + j * m)] = alpha * s + beta * c_ref[static_cast<size_t>(i + j * m)];
            }
        }
        crtblas_status_t rc2 = crtblas_dgemm(
            ctx, CRTBLAS_COL_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS,
            m, n, k, alpha, a_cm.data(), k, b_cm.data(), k, beta, c_cm.data(), m, nullptr);
        double max_err = 0.0;
        for (size_t idx = 0; idx < c_cm.size(); ++idx) {
            max_err = std::max(max_err, std::abs(c_cm[idx] - c_ref[idx]));
        }
        if (rc2 != CRTBLAS_OK || max_err > 1e-11) {
            std::fprintf(stderr, "  FAIL col-major/trans/alpha/beta test: rc=%d max_err=%g\n",
                         static_cast<int>(rc2), max_err);
            crtblas_destroy(ctx);
            return 3;
        }
        std::printf("  PASS col-major + TransA + alpha/beta non-square (73x59x131): max_err=%.3e\n", max_err);

        // Safety guard test: extreme row spread should trigger CRTBLAS_ERR_FALLBACK and leave C untouched
        crtblas_set_max_spread(ctx, 40u);
        a_cm[0] = 1e20;
        a_cm[1] = 1.0;
        std::vector<double> c_before = c_cm;
        crtblas_status_t rc3 = crtblas_dgemm(
            ctx, CRTBLAS_COL_MAJOR, CRTBLAS_TRANS, CRTBLAS_NO_TRANS,
            m, n, k, alpha, a_cm.data(), k, b_cm.data(), k, beta, c_cm.data(), m, nullptr);
        if (rc3 != CRTBLAS_ERR_FALLBACK || c_cm != c_before) {
            std::fprintf(stderr, "  FAIL safety guard test: rc=%d\n", static_cast<int>(rc3));
            crtblas_destroy(ctx);
            return 4;
        }
        std::printf("  PASS dynamic-range safety guard (fallback triggered, host C untouched)\n");
        crtblas_set_max_spread(ctx, 0u);
    }

    crtblas_destroy(ctx);
    return 0;
}

static int run_bench(const char *dev, const std::vector<int64_t> &sizes, int iters) {
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context for device '%s'\n", dev ? dev : "auto");
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("\n=== Benchmark [%u] %s (DP4A=%d, CoopMat=%d, Subgrp=%u) ===\n",
                info->index, info->name, info->has_dp4a_signed, info->has_coop_matrix, info->subgroup_size);
    std::printf("%-6s | %-11s %-9s | %-11s %-9s | %-7s | %-10s | %-28s\n",
                "N", "Native(ms)", "Nat GFLOP", "Ozaki(ms)", "Oz GFLOP", "Speedup", "E2E(ms)", "Stages(split/gemm/crt ms)");
    std::printf("-------+-----------------------+-----------------------+---------+------------+------------------------------\n");

    std::mt19937_64 rng(7);
    std::normal_distribution<double> dist(0.0, 1.0);

    for (int64_t N : sizes) {
        int64_t M = N, K = N;
        std::vector<double> A(static_cast<size_t>(M * K));
        std::vector<double> B(static_cast<size_t>(K * N));
        std::vector<double> C_oz(static_cast<size_t>(M * N));
        std::vector<double> C_nat(static_cast<size_t>(M * N));
        for (auto &v : A) v = dist(rng);
        for (auto &v : B) v = dist(rng);

        double gflops_work = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) * 1e-9;

        double nat_ms = 0.0, oz_ms = 0.0;
        crtblas_timing_t oz_t{};
        int n_iters = (N >= 2048) ? std::min(iters, 7) : iters;
        if (crtblas_bench_resident(ctx, M, N, K, A.data(), B.data(), C_nat.data(), 1, 1, n_iters, &nat_ms, nullptr) != CRTBLAS_OK ||
            crtblas_bench_resident(ctx, M, N, K, A.data(), B.data(), C_oz.data(),  0, 1, n_iters, &oz_ms, &oz_t) != CRTBLAS_OK) {
            std::fprintf(stderr, "Benchmark failed at N=%lld\n", static_cast<long long>(N));
            continue;
        }

        // Quick max diff between resident native FP64 and resident Ozaki-II
        double max_diff = 0.0;
        for (size_t i = 0; i < C_oz.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(C_oz[i] - C_nat[i]));
        }

        // Measure end-to-end (including PCIe upload/download)
        std::vector<double> e2e_samples;
        for (int i = 0; i < std::min(n_iters, 5); ++i) {
            crtblas_timing_t et{};
            crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                          M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C_oz.data(), N, &et);
            e2e_samples.push_back(et.total_wall_ms);
        }
        std::sort(e2e_samples.begin(), e2e_samples.end());
        double e2e_ms = e2e_samples[e2e_samples.size() / 2];

        double nat_gf = gflops_work / (nat_ms * 1e-3);
        double oz_gf  = gflops_work / (oz_ms * 1e-3);
        std::printf("%-6lld | %11.3f %9.1f | %11.3f %9.1f | %6.2fx | %10.3f | %.2f / %.2f / %.2f (diff=%.1e)\n",
                    static_cast<long long>(N),
                    nat_ms, nat_gf, oz_ms, oz_gf, nat_ms / oz_ms, e2e_ms,
                    oz_t.split_ms, oz_t.gemm_ms, oz_t.reconstruct_ms, max_diff);
        std::fflush(stdout);
    }

    crtblas_destroy(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || std::strcmp(argv[1], "--list") == 0) {
        print_devices();
        return 0;
    }
    if (std::strcmp(argv[1], "--verify") == 0) {
        if (argc < 7) {
            std::fprintf(stderr, "Usage: %s --verify <dev> <dir> <M> <N> <K>\n", argv[0]);
            return 1;
        }
        return run_verify_files(argv[2], argv[3], std::atoll(argv[4]), std::atoll(argv[5]), std::atoll(argv[6]));
    }
    if (std::strcmp(argv[1], "--bench") == 0) {
        const char *dev = (argc >= 3) ? argv[2] : "";
        int iters = (argc >= 4) ? std::atoi(argv[3]) : 9;
        std::vector<int64_t> sizes = {128, 512, 1024, 2048};
        if (argc >= 5) {
            sizes.clear();
            for (int i = 4; i < argc; ++i) sizes.push_back(std::atoll(argv[i]));
        }
        return run_bench(dev, sizes, iters);
    }
    std::fprintf(stderr, "Unknown option: %s\n", argv[1]);
    return 1;
}
