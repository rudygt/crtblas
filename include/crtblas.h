#ifndef CRTBLAS_H
#define CRTBLAS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CRTBLAS_ROW_MAJOR = 101,
    CRTBLAS_COL_MAJOR = 102
} crtblas_layout_t;

typedef enum {
    CRTBLAS_NO_TRANS   = 111,
    CRTBLAS_TRANS      = 112,
    CRTBLAS_CONJ_TRANS = 113
} crtblas_trans_t;

typedef enum {
    CRTBLAS_UPPER = 121,
    CRTBLAS_LOWER = 122
} crtblas_uplo_t;

typedef enum {
    CRTBLAS_OK              = 0,
    CRTBLAS_ERR_NO_DEVICE   = -1,
    CRTBLAS_ERR_VULKAN      = -2,
    CRTBLAS_ERR_INVALID_ARG = -3,
    CRTBLAS_ERR_FALLBACK    = 1,  /* Input triggered safety guard (NaN/Inf/spread/truncation/limits) */
    CRTBLAS_ERR_CORRUPTED   = 2   /* The GPU multiplied wrongly, see crtblas_set_verify */
} crtblas_status_t;

/* Accuracy contract modes controlling input-splitting safety guards:
 *  - CRTBLAS_ACCURACY_FAST:
 *      Only guards NaN/Inf and hardware/K limits. Standard Ozaki-II normwise-accurate mode
 *      (|C_ij - (AB)_ij| <= O(K * 2^-P(K) * ||A_i||_inf * ||B_j||_inf)).
 *      May truncate small entries in rows/columns with wide exponent spread.
 *  - CRTBLAS_ACCURACY_ACCURATE:
 *      FP64: |C_ij - (AB)_ij| <= 2^-38 * sum_k |A_ik||B_kj|, or CRTBLAS_ERR_FALLBACK. This holds if the
 *      exponent spread of every row of A and column of B is <= P(K) - 40 (16 bits at K<=2048, shrinking
 *      with K). With a wider spread, an extra low-precision product checks it for each element.
 *      FP128: allows spread <= P(K) - 88 (32 bits at K<=2048, shrinking with K), without that check.
 *  - CRTBLAS_ACCURACY_STRICT:
 *      Zero input-bit truncation allowed (exact per-element dropped-bit check during split).
 *      Returns CRTBLAS_ERR_FALLBACK whenever any non-zero input mantissa bit would be truncated.
 *      When CRTBLAS_OK is returned, the result is the exact correctly-rounded mathematical
 *      product (<= 0.5 ULP of the infinite-precision dot product, immune to cancellation).
 *      This covers op(A) * op(B), and for ZGEMM its real and imaginary parts separately. Applying
 *      alpha and beta (other than alpha = 1, beta = 0) then rounds again in FP64 arithmetic.
 */
typedef enum {
    CRTBLAS_ACCURACY_FAST     = 0,
    CRTBLAS_ACCURACY_ACCURATE = 1,
    CRTBLAS_ACCURACY_STRICT   = 2
} crtblas_accuracy_t;

/* Diagnostic bitmask reported in crtblas_timing_t::flags */
#define CRTBLAS_FLAG_NONFINITE 0x1u /* NaN or Inf encountered in A or B */
#define CRTBLAS_FLAG_SPREAD    0x2u /* Row/column exponent spread exceeded max_spread */
#define CRTBLAS_FLAG_TRUNCATED 0x4u /* At least one non-zero input mantissa bit was truncated */
#define CRTBLAS_FLAG_CORRUPTED 0x10u /* crtblas_set_verify found a wrong product */
#define CRTBLAS_FLAG_INACCURATE 0x8u /* Set with SPREAD, unless ACCURATE found the result accurate anyway */

typedef struct {
    uint32_t index;
    char     name[256];
    uint32_t vendor_id;
    uint32_t device_type; /* VkPhysicalDeviceType */
    int      has_dp4a_signed;
    int      has_dp4a_unsigned;
    int      has_coop_matrix;    /* crtblas_device_info: the matrix units are used.
                                  * crtblas_list_devices: has NVIDIA matrix units (others are timed when opened) */
    int      has_fp64;
    int      has_int64;
    uint32_t subgroup_size;
    uint32_t max_shared_mem;
} crtblas_device_info_t;

typedef struct {
    double split_ms;
    double gemm_ms;
    double reconstruct_ms;
    double total_gpu_ms;
    double total_wall_ms;
    uint32_t flags;
    uint32_t max_spread;
} crtblas_timing_t;

typedef struct crtblas_ctx crtblas_ctx_t;

/* Enumerate available Vulkan compute devices. Returns count written (or total if out==NULL). */
int crtblas_list_devices(crtblas_device_info_t *out, int max_count);

/* Create a Vulkan Ozaki-II context.
 * device_spec: NULL/empty uses CRTBLAS_DEVICE env var or auto-selects best DP4A GPU;
 *              may be an integer index ("0", "1") or case-insensitive name substring ("1080", "4070", "radv").
 * Thread safety: a crtblas_ctx_t instance is NOT thread-safe; serialize calls externally
 *                or create one context per thread.
 */
crtblas_ctx_t *crtblas_create(const char *device_spec);
void crtblas_destroy(crtblas_ctx_t *ctx);
const crtblas_device_info_t *crtblas_device_info(const crtblas_ctx_t *ctx);

/* Set the numerical accuracy mode (FAST / ACCURATE / STRICT) and clear any explicit spread override. */
void crtblas_set_accuracy(crtblas_ctx_t *ctx, crtblas_accuracy_t mode);

/* Explicitly override the dynamic-range safety guard (max allowed intra-row/col exponent spread;
 * 0 disables the spread guard while keeping NaN/Inf and STRICT truncation checks). With an explicit
 * limit, a wider spread is always refused, even if the result would be accurate. */
void crtblas_set_max_spread(crtblas_ctx_t *ctx, uint32_t max_spread);

/* Checks of the products on the GPU, for example for an unstable GPU or a flipped bit in its memory:
 *  - CRTBLAS_VERIFY_OFF: no check. The default, unless the environment variable CRTBLAS_VERIFY is fast or full.
 *  - CRTBLAS_VERIFY_FAST:
 *      Tests if the size of each reconstructed whole number is possible. Takes about 0 to 3 % more GPU time.
 *      Finds 55 to 99 % of single wrong sums, depending on K, and nearly always finds errors in many elements.
 *      Misses errors that are the same in all channels, such as a missing part of a product.
 *  - CRTBLAS_VERIFY_FULL:
 *      Also multiplies the INT32 sums of all channels by random numbers, adds them up, and compares that with
 *      the same total computed from the factors. Both are exact, so it needs no tolerance. If any sums are
 *      wrong, it finds that with a probability above 1 - 2^-25. Takes about 8 % more GPU time for
 *      N = 4096, and more for smaller products.
 * After an error, the call returns CRTBLAS_ERR_CORRUPTED, with C as described for CRTBLAS_ERR_FALLBACK, and may
 * be repeated. The checks do not cover transfers, the rounding of the result, the benchmark helpers or
 * solve_spd.
 */
typedef enum {
    CRTBLAS_VERIFY_OFF  = 0,
    CRTBLAS_VERIFY_FAST = 1,
    CRTBLAS_VERIFY_FULL = 2
} crtblas_verify_t;

/* Returns CRTBLAS_ERR_VULKAN, and keeps the earlier mode, if the checks cannot be set up. */
crtblas_status_t crtblas_set_verify(crtblas_ctx_t *ctx, crtblas_verify_t mode);

/* Test helper: in the next product, replace one INT32 sum before the check and the reconstruction. `index`
 * counts in the array [channels, M, N rounded up to a multiple of 4]. Several calls replace several sums. */
void crtblas_debug_corrupt_sum(crtblas_ctx_t *ctx, int64_t index, int32_t value);

/* Full Ozaki-II FP64 DGEMM: C = alpha * op(A) * op(B) + beta * C.
 * Notes:
 *  - NaN/Inf in A, B, alpha, or beta always returns CRTBLAS_ERR_FALLBACK with host C untouched
 *    (even when max_spread == 0).
 *  - K > 131071 returns CRTBLAS_ERR_FALLBACK with host C untouched so callers/shims can fall back to
 *    CPU BLAS cleanly.
 *  - Products that exceed the GPU's buffer limits or memory are computed in blocks of rows and columns,
 *    with the same bits as in one piece. If such a product returns an error, C is untouched if
 *    beta != 0. With beta == 0, blocks that were already done may have been written to C.
 *  - When beta == 0.0, input C is never read (matching BLAS DGEMM NaN semantics).
 */
crtblas_status_t crtblas_dgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    double alpha,
    const double *A, int64_t lda,
    const double *B, int64_t ldb,
    double beta,
    double *C, int64_t ldc,
    crtblas_timing_t *timing_out /* optional, may be NULL */
);

/* FP64 DSYRK: C = alpha * A * A^T + beta * C, or alpha * A^T * A + beta * C if `trans` is not
 * CRTBLAS_NO_TRANS. C is N x N, and only its triangle given by `uplo` is used and changed.
 * The result has the same bits as crtblas_dgemm with the same matrix as A and B, which is also fast:
 * both upload A once and compute one triangle on the GPU. See crtblas_dgemm for the notes.
 */
crtblas_status_t crtblas_dsyrk(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_uplo_t uplo,
    crtblas_trans_t trans,
    int64_t N, int64_t K,
    double alpha,
    const double *A, int64_t lda,
    double beta,
    double *C, int64_t ldc,
    crtblas_timing_t *timing_out /* optional, may be NULL */
);

/* Benchmark helper: keeps A, B, C resident in device-local VRAM and runs `iters` iterations
 * of either Ozaki-II (mode=0) or native Vulkan FP64 GEMM (mode=1).
 * Outputs median GPU time in milliseconds via *median_ms_out and final result in C_out (if non-NULL).
 */
crtblas_status_t crtblas_bench_resident(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const double *A, const double *B,
    double *C_out,
    int mode,          /* 0 = Ozaki-II DP4A, 1 = Native Vulkan FP64 */
    int warmup_iters,
    int bench_iters,
    double *median_ms_out,
    crtblas_timing_t *last_timing_out
);

/* Debug/verification helper: also copies out the raw 16 x M x N INT32 dot products. */
crtblas_status_t crtblas_dgemm_debug_sums(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const double *A, const double *B,
    int32_t *raw_sums_out, /* [16 * M * N], may be NULL */
    double *C_out,
    crtblas_timing_t *timing_out
);

/* Portable 16-byte IEEE-754 complex double (FP64 real + imaginary).
 * Bit-for-bit identical in memory to C99 `double _Complex`, C++ `std::complex<double>`,
 * Fortran `COMPLEX*16`, NumPy `complex128`, and Julia `ComplexF64`.
 */
typedef struct {
    double re;
    double im;
} crtblas_c128_t;

/* Full Ozaki-II complex FP64 ZGEMM: C = alpha * op(A) * op(B) + beta * C.
 * Supports CRTBLAS_NO_TRANS, CRTBLAS_TRANS, and CRTBLAS_CONJ_TRANS.
 * Uploads real/imaginary planes once and evaluates the 4 real products GPU-resident
 * (numerically stable regardless of real/imaginary scale ratio).
 * CRTBLAS_ACCURACY_STRICT instead uses 2 real products with inner dimension 2K, to round each part
 * only once. It therefore needs K <= 65535, and real and imaginary parts of similar size.
 * Large products are computed in blocks, see crtblas_dgemm. Otherwise host C is untouched on
 * CRTBLAS_ERR_FALLBACK.
 */
crtblas_status_t crtblas_zgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_c128_t alpha,
    const crtblas_c128_t *A, int64_t lda,
    const crtblas_c128_t *B, int64_t ldb,
    crtblas_c128_t beta,
    crtblas_c128_t *C, int64_t ldc,
    crtblas_timing_t *timing_out /* optional, may be NULL */
);

/* Portable 16-byte IEEE-754 binary128 (FP128 / quad precision) value.
 * Bit-for-bit identical in memory to GCC/Clang __float128 / _Float128 and Fortran REAL(16)
 * on little-endian hosts (lo = bits 0..63, hi = bits 64..127).
 */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} crtblas_f128_t;

/* Full Ozaki-II IEEE-754 binary128 (FP128 / quad precision) GEMM using 34 coprime INT8 channels:
 *   C = alpha * op(A) * op(B) + beta * C
 * Notes:
 *  - Delivers full 113-bit mantissa precision (~34 decimal digits) across the 15-bit exponent range
 *    (normals and subnormals down to 2^-16494) on GPUs with zero native FP128 hardware.
 *  - NaN/Inf in A, B, alpha, or beta returns CRTBLAS_ERR_FALLBACK with host C untouched.
 *  - K > 131071 returns CRTBLAS_ERR_FALLBACK. Large products are computed in blocks, see crtblas_dgemm.
 */
crtblas_status_t crtblas_qgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_f128_t alpha,
    const crtblas_f128_t *A, int64_t lda,
    const crtblas_f128_t *B, int64_t ldb,
    crtblas_f128_t beta,
    crtblas_f128_t *C, int64_t ldc,
    crtblas_timing_t *timing_out
);

/* Debug/verification helper for FP128: copies out raw 34 x M x N INT32 sums and C_out. */
crtblas_status_t crtblas_qgemm_debug_sums(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const crtblas_f128_t *A, const crtblas_f128_t *B,
    int32_t *raw_sums_out, /* [34 * M * N], may be NULL */
    crtblas_f128_t *C_out,
    crtblas_timing_t *timing_out
);

/* GPU-resident benchmark helper for FP128 (34-channel Ozaki-II QGEMM). */
crtblas_status_t crtblas_bench_qgemm_resident(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const crtblas_f128_t *A, const crtblas_f128_t *B,
    crtblas_f128_t *C_out,
    int warmup_iters,
    int bench_iters,
    double *median_ms_out,
    crtblas_timing_t *last_timing_out
);

/* --- GPU-resident device buffers --- */

typedef struct crtblas_buf crtblas_buf_t;

/* Allocate a device-local GPU buffer of `bytes` bytes owned by `ctx`.
 * Free every buffer with crtblas_buf_free(ctx, buf) before calling crtblas_destroy(ctx).
 * Returns NULL on invalid arguments or allocation failure.
 */
crtblas_buf_t *crtblas_buf_alloc(crtblas_ctx_t *ctx, size_t bytes);
void crtblas_buf_free(crtblas_ctx_t *ctx, crtblas_buf_t *buf);
size_t crtblas_buf_size(const crtblas_buf_t *buf);

/* Copy `bytes` between host memory and a GPU buffer at byte offset `offset`. */
crtblas_status_t crtblas_buf_upload(
    crtblas_ctx_t *ctx,
    crtblas_buf_t *dst,
    size_t offset,
    const void *src,
    size_t bytes
);
crtblas_status_t crtblas_buf_download(
    crtblas_ctx_t *ctx,
    const crtblas_buf_t *src,
    size_t offset,
    void *dst,
    size_t bytes
);

/* GPU-resident FP64 DGEMM: C = alpha * op(A) * op(B) + beta * C.
 * A, B, C must be buffers allocated from `ctx`. A and B may alias (e.g. X^T * X);
 * C must not alias A or B. On CRTBLAS_ERR_FALLBACK, A and B are untouched and C's
 * contents are unspecified.
 */
crtblas_status_t crtblas_dgemm_dev(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    double alpha,
    const crtblas_buf_t *A, int64_t lda,
    const crtblas_buf_t *B, int64_t ldb,
    double beta,
    crtblas_buf_t *C, int64_t ldc,
    crtblas_timing_t *timing_out /* optional, may be NULL */
);

/* GPU-resident FP128 QGEMM: C = alpha * op(A) * op(B) + beta * C.
 * Supports alpha in {+1, -1} with beta == 0, plus alpha == 0 with beta in {0, 1}
 * (other scalar combinations return CRTBLAS_ERR_INVALID_ARG).
 * A and B may alias; C must not alias A or B. On CRTBLAS_ERR_FALLBACK, A and B are untouched and
 * C's contents are unspecified.
 */
crtblas_status_t crtblas_qgemm_dev(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_f128_t alpha,
    const crtblas_buf_t *A, int64_t lda,
    const crtblas_buf_t *B, int64_t ldb,
    crtblas_f128_t beta,
    crtblas_buf_t *C, int64_t ldc,
    crtblas_timing_t *timing_out /* optional, may be NULL */
);

#ifdef __cplusplus
}
#endif

#endif /* CRTBLAS_H */
