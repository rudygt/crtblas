// The GPU part of src/multiprecision.cpp, implemented in src/crtblas.cpp. Not part of the public interface.
#pragma once

#include "crtblas.h"

namespace crtblas_residues {

// Memory that the GPU can copy from. Valid until the next call of any crtblas function. Null if out of memory.
void *staging(crtblas_ctx_t *ctx, size_t bytes);

// Copies `bytes` from the start of the staging memory to `dst`.
bool upload(crtblas_ctx_t *ctx, crtblas_buf_t *dst, size_t offset, size_t bytes);

// The sums of shaders/residue_syrk.comp for all P primes: sums[prime][row - 64 J][column - 64 J], with N - 64 J rows
// and 64 columns. `scratch` needs room for them. Valid until the next call of any crtblas function. Null on error.
const uint32_t *products(crtblas_ctx_t *ctx, const crtblas_buf_t *L, const crtblas_buf_t *primes,
                         crtblas_buf_t *scratch, uint32_t N, uint32_t J, uint32_t P);

} // namespace crtblas_residues
