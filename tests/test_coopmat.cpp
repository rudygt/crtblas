// Compares the cross-vendor cooperative-matrix shader with the DP4A shader, bit by bit.
#include "crtblas.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : nullptr;
    set_env("CRTBLAS_NO_COOPMAT", "1");
    crtblas_ctx_t *dp4a = crtblas_create(dev);
    set_env("CRTBLAS_NO_COOPMAT", "0");
    set_env("CRTBLAS_COOPMAT", "khr");
    crtblas_ctx_t *khr = crtblas_create(dev);
    if (!dp4a || !khr) {
        std::fprintf(stderr, "Failed to open device\n");
        return 1;
    }
    std::printf("=== Cooperative-Matrix Suite on %s ===\n", crtblas_device_info(khr)->name);
    if (crtblas_device_info(dp4a)->has_coop_matrix) {
        std::fprintf(stderr, "FAIL: DP4A context reports active matrix units with CRTBLAS_NO_COOPMAT=1\n");
        crtblas_destroy(dp4a);
        crtblas_destroy(khr);
        return 1;
    }
    if (!crtblas_device_info(khr)->has_coop_matrix) {
        std::printf("SKIPPED: no suitable VK_KHR_cooperative_matrix format\n");
        return 0;
    }

    // Small, because drivers that emulate cooperative matrices are very slow. The sizes cover full tiles,
    // every kind of edge, and one tile of K more than a multiple.
    const int64_t sizes[][3] = {{1, 1, 1},     {3, 5, 7},       {16, 16, 16},   {17, 15, 33},   {64, 8, 64},
                                {127, 129, 65}, {128, 128, 128}, {130, 121, 31}, {200, 77, 100}, {33, 250, 48}};
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    int failures = 0;
    const auto R = CRTBLAS_ROW_MAJOR;
    const auto NT = CRTBLAS_NO_TRANS, T = CRTBLAS_TRANS;
    auto check = [&](const char *what, int64_t M, int64_t N, int64_t K, int r1, int r2, const void *x, const void *y,
                     size_t bytes) {
        if (r1 != 0 || r2 != 0 || std::memcmp(x, y, bytes) != 0) {
            std::printf("  FAIL %s %lldx%lldx%lld (status %d, %d)\n", what, (long long)M, (long long)N, (long long)K,
                        r1, r2);
            ++failures;
        }
    };
    for (const auto &s : sizes) {
        const int64_t M = s[0], N = s[1], K = s[2];
        std::vector<double> a(M * K), b(K * N), x(M * N), y(M * N);
        for (double &v : a) v = uni(rng);
        for (double &v : b) v = uni(rng);
        int r1 = crtblas_dgemm(dp4a, R, NT, NT, M, N, K, 1.0, a.data(), K, b.data(), N, 0.0, x.data(), N, nullptr);
        int r2 = crtblas_dgemm(khr, R, NT, NT, M, N, K, 1.0, a.data(), K, b.data(), N, 0.0, y.data(), N, nullptr);
        check("dgemm", M, N, K, r1, r2, x.data(), y.data(), x.size() * 8);

        std::vector<double> sx(M * M), sy(M * M); // A * A^T skips tiles above the diagonal
        r1 = crtblas_dgemm(dp4a, R, NT, T, M, M, K, 1.0, a.data(), K, a.data(), K, 0.0, sx.data(), M, nullptr);
        r2 = crtblas_dgemm(khr, R, NT, T, M, M, K, 1.0, a.data(), K, a.data(), K, 0.0, sy.data(), M, nullptr);
        check("symmetric dgemm", M, M, K, r1, r2, sx.data(), sy.data(), sx.size() * 8);
    }
    crtblas_destroy(dp4a);
    crtblas_destroy(khr);
    if (failures) return 1;
    std::printf("ALL COOPERATIVE-MATRIX TESTS PASS!\n");
    return 0;
}
