// The GPU part of src/multiprecision.cpp, implemented in src/crtblas.cpp. Not part of the public interface.
#pragma once

#include "crtblas.h"

namespace crtblas_residues {

struct Buffers {
    crtblas_buf_t *residues, *tables, *sums, *block; // see shaders/residue_solve.comp
};

// Compiles the shaders for numbers of `words` words, P primes for the products and Q primes for the solution.
bool prepare(crtblas_ctx_t *ctx, uint32_t words, uint32_t P, uint32_t Q, const Buffers &buffers);

// Memory that the GPU can copy from. Valid until the next call of any crtblas function. Null if out of memory.
void *staging(crtblas_ctx_t *ctx, size_t bytes);

// Runs shaders/residue_syrk.comp for all P primes. Returns the sums [prime][i][j] for the 64 rows of the block on the
// diagonal. Valid until the next call of any crtblas function. Null on error.
const uint32_t *products(crtblas_ctx_t *ctx, const Buffers &buffers, uint32_t N, uint32_t J, uint32_t P);

// Copies `bytes` from the staging memory to the block buffer and runs shaders/residue_solve.comp. Returns the first
// `result_bytes` of that buffer, and then its last word. Valid and null as above.
const void *finish(crtblas_ctx_t *ctx, const Buffers &buffers, uint32_t N, uint32_t J, uint32_t P, size_t bytes,
                   size_t result_bytes);

} // namespace crtblas_residues
