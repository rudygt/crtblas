// C interface to the FP128 eigensolver, for the language bindings. Part of libcrtblas_eigh.so, which
// also contains the rest of crtblas and needs no LAPACK.

#include "../examples/fp128_eigen.hpp"

#include <new>

// Uses the lower triangle of A. A and Z are n x n and row-major, with eigenvectors in the columns of Z.
//
// fp64_eigh receives an m x m symmetric matrix, overwrites it with the eigenvectors (one per row), fills
// w with the ascending eigenvalues, and sets *ok to 1. *ok is 0 before the call, so a callback that is
// aborted, for example by an exception, counts as failed.
//
// Returns a fp128_eigen::Status, or -1 when out of memory.
extern "C" int crtblas_eigh_f128(crtblas_ctx_t *ctx, int n, const crtblas_f128_t *A, crtblas_f128_t *w,
                                 crtblas_f128_t *Z, void (*fp64_eigh)(int m, double *a, double *w, int *ok)) {
    using fp128_eigen::quad;
    try {
        const size_t N = static_cast<size_t>(n);
        const quad *a = reinterpret_cast<const quad *>(A);
        std::vector<quad> full(N * N);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j <= i; ++j) full[N * i + j] = full[N * j + i] = a[N * i + j];
        }
        return static_cast<int>(fp128_eigen::eigh(
            ctx, n, full.data(), reinterpret_cast<quad *>(w), reinterpret_cast<quad *>(Z), nullptr, false,
            [&](int m, std::vector<double> &v, std::vector<double> &vals) {
                vals.resize(static_cast<size_t>(m));
                int ok = 0;
                fp64_eigh(m, v.data(), vals.data(), &ok);
                return ok == 1;
            }));
    } catch (const std::bad_alloc &) {
        return -1;
    }
}
