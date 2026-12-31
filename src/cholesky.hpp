// Cholesky factorization on the GPU, used by the LD_PRELOAD shim. Not part of the C API, because it needs
// LAPACK for small blocks on the CPU.
#pragma once

#include "crtblas.h"

#include <functional>

// Factors a small w x w block on the CPU. L and V are in the same order as A, with leading dimension ld. Overwrites
// the lower triangle of L with its Cholesky factor, and writes the inverse of that to the lower triangle of V.
// Returns false if the block is not positive definite.
using CholeskyBlock = std::function<bool(int64_t w, int64_t ld, double *L, double *V)>;

// Overwrites the lower triangle of the n x n matrix A with L, where A = L L^T, like LAPACK's DPOTRF. If `by_rows`,
// the rows of A are contiguous (DPOTRF with uplo = 'U'), otherwise its columns (uplo = 'L'). The other triangle is
// neither read nor written.
//
// A is unchanged unless this returns CRTBLAS_OK. It returns CRTBLAS_ERR_FALLBACK for a nonpositive pivot or one
// close to rounding error, NaN or Inf, matrices too large for the GPU, and STRICT mode. FAST and ACCURATE agree.
crtblas_status_t crtblas_cholesky(crtblas_ctx_t *ctx, bool by_rows, int64_t n, double *A, int64_t lda,
                                  const CholeskyBlock &factor, crtblas_timing_t *timing_out);
