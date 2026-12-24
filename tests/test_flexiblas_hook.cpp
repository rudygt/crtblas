// Live end-to-end test linking directly against upstream libflexiblas.so
// and exercising the CRTBLAS hook across the Fortran and CBLAS versions of DGEMM, DSYRK and ZGEMM.
// Compile with -DFLEXIBLAS_INTEGER8 for libflexiblas64.so (ILP64).
// These checks also pass on plain CPU BLAS; tests/check_flexiblas.py verifies the offload counts.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef FLEXIBLAS_INTEGER8
using fb_int = int64_t;
#else
using fb_int = int;
#endif

extern "C" {
void dgemm_(const char *transa, const char *transb,
            const fb_int *m, const fb_int *n, const fb_int *k,
            const double *alpha, const double *a, const fb_int *lda,
            const double *b, const fb_int *ldb,
            const double *beta, double *c, const fb_int *ldc,
            size_t len_a, size_t len_b);

void cblas_dgemm(int layout, int TransA, int TransB,
                 const fb_int M, const fb_int N, const fb_int K,
                 const double alpha, const double *A, const fb_int lda,
                 const double *B, const fb_int ldb,
                 const double beta, double *C, const fb_int ldc);

void dsyrk_(const char *uplo, const char *trans, const fb_int *n, const fb_int *k,
            const double *alpha, const double *a, const fb_int *lda,
            const double *beta, double *c, const fb_int *ldc, size_t len_u, size_t len_t);

void cblas_dsyrk(int layout, int Uplo, int Trans, const fb_int N, const fb_int K,
                 const double alpha, const double *A, const fb_int lda,
                 const double beta, double *C, const fb_int ldc);

void zgemm_(const char *transa, const char *transb,
            const fb_int *m, const fb_int *n, const fb_int *k,
            const std::complex<double> *alpha, const std::complex<double> *a, const fb_int *lda,
            const std::complex<double> *b, const fb_int *ldb,
            const std::complex<double> *beta, std::complex<double> *c, const fb_int *ldc,
            size_t len_a, size_t len_b);

void cblas_zgemm(int layout, int TransA, int TransB,
                 const fb_int M, const fb_int N, const fb_int K,
                 const void *alpha, const void *A, const fb_int lda,
                 const void *B, const fb_int ldb,
                 const void *beta, void *C, const fb_int ldc);
}

int main() {
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> udist(0.5, 4.0);
    std::uniform_int_distribution<int> sdist(0, 1);

    // 1. Small call (64x64) -> chains cleanly to FlexiBLAS Netlib backend
    {
        fb_int n = 64;
        std::vector<double> A(n * n, 1.0), B(n * n, 2.0), C(n * n, 0.0);
        double alpha = 1.0, beta = 0.0;
        dgemm_("N", "N", &n, &n, &n, &alpha, A.data(), &n, B.data(), &n, &beta, C.data(), &n, 1, 1);
        if (std::abs(C[0] - 128.0) > 1e-12) {
            std::fprintf(stderr, "FAIL small dgemm_: got %g expected 128\n", C[0]);
            return 1;
        }
        std::printf("PASS FlexiBLAS small dgemm_ (64x64)\n");
    }

    // 2. Large well-scaled Fortran dgemm_ (640x640) -> offloaded to Vulkan crtblas!
    {
        fb_int n = 640;
        std::vector<double> A(n * n), B(n * n), C(n * n, 0.0);
        for (auto &v : A) v = udist(rng) * (sdist(rng) ? 1.0 : -1.0);
        for (auto &v : B) v = udist(rng) * (sdist(rng) ? 1.0 : -1.0);
        double alpha = 1.0, beta = 0.0;
        dgemm_("N", "N", &n, &n, &n, &alpha, A.data(), &n, B.data(), &n, &beta, C.data(), &n, 1, 1);

        // Verify sampled dot products directly
        double max_err = 0.0;
        for (int j = 0; j < n; j += 64) {
            for (int i = 0; i < n; i += 64) {
                double ref = 0.0;
                for (int k = 0; k < n; ++k) ref += A[k * n + i] * B[j * n + k];
                max_err = std::max(max_err, std::abs(C[j * n + i] - ref));
            }
        }
        if (max_err > 1e-10) {
            std::fprintf(stderr, "FAIL FlexiBLAS large dgemm_: max_err=%g\n", max_err);
            return 2;
        }
        std::printf("PASS FlexiBLAS large Fortran dgemm_ (640x640, max_err=%.2e)\n", max_err);
    }

    // 3. Large well-scaled CBLAS cblas_dgemm (640x640, RowMajor) -> offloaded to Vulkan crtblas!
    {
        fb_int n = 640;
        std::vector<double> A(n * n), B(n * n), C(n * n, 0.0);
        for (auto &v : A) v = udist(rng) * (sdist(rng) ? 1.0 : -1.0);
        for (auto &v : B) v = udist(rng) * (sdist(rng) ? 1.0 : -1.0);
        cblas_dgemm(101, 111, 111, n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n);

        double max_err = 0.0;
        for (int i = 0; i < n; i += 64) {
            for (int j = 0; j < n; j += 64) {
                double ref = 0.0;
                for (int k = 0; k < n; ++k) ref += A[i * n + k] * B[k * n + j];
                max_err = std::max(max_err, std::abs(C[i * n + j] - ref));
            }
        }
        if (max_err > 1e-10) {
            std::fprintf(stderr, "FAIL FlexiBLAS large cblas_dgemm: max_err=%g\n", max_err);
            return 3;
        }
        std::printf("PASS FlexiBLAS large cblas_dgemm (640x640, max_err=%.2e)\n", max_err);
    }

    // Large dsyrk_ and cblas_dsyrk (800x800) of the lower triangle in column-major order -> offloaded!
    {
        fb_int n = 800;
        std::vector<double> A(n * n), C(n * n, 7.0), D = C;
        for (auto &v : A) v = udist(rng) * (sdist(rng) ? 1.0 : -1.0);
        double alpha = 1.0, beta = 0.0;
        dsyrk_("L", "T", &n, &n, &alpha, A.data(), &n, &beta, C.data(), &n, 1, 1);
        cblas_dsyrk(101, 121, 111, n, n, alpha, A.data(), n, beta, D.data(), n);
        double max_err = 0.0;
        for (int j = 0; j < n; j += 50) {
            for (int i = 0; i < n; i += 50) {
                double ref = 0.0;
                for (int k = 0; k < n; ++k) ref += A[i * n + k] * A[j * n + k];
                if (i < j) ref = 7.0;
                max_err = std::max({max_err, std::abs(C[j * n + i] - ref), std::abs(D[j * n + i] - ref)});
            }
        }
        if (max_err > 1e-10) {
            std::fprintf(stderr, "FAIL FlexiBLAS large dsyrk: max_err=%g\n", max_err);
            return 6;
        }
        std::printf("PASS FlexiBLAS large dsyrk_ and cblas_dsyrk (800x800, max_err=%.2e)\n", max_err);
    }

    // 4. Reviewer spread=30 cancellation embedded in 512x512 -> safety guard chains back to FlexiBLAS backend!
    {
        fb_int n = 512;
        std::vector<double> A(n * n, 0.0), B(n * n, 0.0), C(n * n, 0.0);
        // Row-major via cblas_dgemm: A[0,0]=1, A[0,1]=2^-30+2^-56; B[0,0]=-2^-30, B[1,0]=1
        A[0] = 1.0;
        A[1] = std::ldexp(1.0, -30) + std::ldexp(1.0, -56);
        B[0] = -std::ldexp(1.0, -30);
        B[n] = 1.0;
        cblas_dgemm(101, 111, 111, n, n, n, 1.0, A.data(), n, B.data(), n, 0.0, C.data(), n);
        if (C[0] != std::ldexp(1.0, -56)) {
            std::fprintf(stderr, "FAIL FlexiBLAS reviewer cancellation fallback: got %g expected 2^-56\n", C[0]);
            return 4;
        }
        std::printf("PASS FlexiBLAS reviewer 512x512 spread=30 cancellation (exact 2^-56)\n");
    }

    // 5. Large complex C = alpha A^H B + beta C (384x384) through zgemm_ and cblas_zgemm -> offloaded!
    {
        fb_int n = 384;
        std::vector<std::complex<double>> A(n * n), B(n * n), C(n * n, {1.0, -2.0}), D = C;
        for (auto &v : A) v = {udist(rng), udist(rng)};
        for (auto &v : B) v = {udist(rng), -udist(rng)};
        std::complex<double> alpha{2.0, -1.0}, beta{-0.5, 0.25};
        zgemm_("C", "N", &n, &n, &n, &alpha, A.data(), &n, B.data(), &n, &beta, C.data(), &n, 1, 1);
        cblas_zgemm(102, 113, 111, n, n, n, &alpha, A.data(), n, B.data(), n, &beta, D.data(), n);

        double max_err = 0.0;
        for (int j = 0; j < n; j += 48) {
            for (int i = 0; i < n; i += 48) {
                std::complex<double> ref = 0.0;
                for (int k = 0; k < n; ++k) ref += std::conj(A[i * n + k]) * B[j * n + k];
                ref = alpha * ref + beta * std::complex<double>(1.0, -2.0);
                max_err = std::max({max_err, std::abs(C[j * n + i] - ref), std::abs(D[j * n + i] - ref)});
            }
        }
        if (!(max_err < 1e-9)) {
            std::fprintf(stderr, "FAIL FlexiBLAS large zgemm_ and cblas_zgemm: max_err=%g\n", max_err);
            return 5;
        }
        std::printf("PASS FlexiBLAS large zgemm_ and cblas_zgemm (384x384, max_err=%.2e)\n", max_err);
    }

    std::printf("ALL FLEXIBLAS NUMERICAL TESTS PASS!\n");
    return 0;
}
