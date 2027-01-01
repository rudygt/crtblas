// Drop-in BLAS / LD_PRELOAD interceptor for crtblas.
// Intercepts LP64 (dgemm_, cblas_dgemm) and ILP64 (dgemm_64_, cblas_dgemm64_) calls, with or
// without the "scipy_" prefix used by the OpenBLAS builds inside NumPy and SciPy wheels.
// Large dense DGEMMs, DSYRKs, ZGEMMs and DPOTRFs (Cholesky) go to Vulkan Ozaki-II; small shapes, non-finite inputs and safety-guard
// triggers transparently fall back to the underlying CPU BLAS.

#include "cholesky.hpp"
#include "crtblas.h"
#include "refusals.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <errno.h>
#include <link.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <vector>

namespace {

// Int is int for LP64 and int64_t for ILP64.
// Fortran BLAS ABI (gfortran / OpenBLAS / Netlib) includes trailing hidden char lengths.
template <typename Int>
using fortran_dgemm_fn = void (*)(const char *, const char *,
                                  const Int *, const Int *, const Int *,
                                  const double *, const double *, const Int *,
                                  const double *, const Int *,
                                  const double *, double *, const Int *,
                                  size_t, size_t);

template <typename Int>
using cblas_dgemm_fn = void (*)(int, int, int,
                                Int, Int, Int,
                                double, const double *, Int,
                                const double *, Int,
                                double, double *, Int);

template <typename Int>
using fortran_dsyrk_fn = void (*)(const char *, const char *, const Int *, const Int *,
                                  const double *, const double *, const Int *,
                                  const double *, double *, const Int *, size_t, size_t);

template <typename Int>
using cblas_dsyrk_fn = void (*)(int, int, int, Int, Int, double, const double *, Int, double, double *, Int);

template <typename Int>
using fortran_zgemm_fn = void (*)(const char *, const char *,
                                  const Int *, const Int *, const Int *,
                                  const crtblas_c128_t *, const crtblas_c128_t *, const Int *,
                                  const crtblas_c128_t *, const Int *,
                                  const crtblas_c128_t *, crtblas_c128_t *, const Int *,
                                  size_t, size_t);

template <typename Int>
using cblas_zgemm_fn = void (*)(int, int, int,
                                Int, Int, Int,
                                const void *, const void *, Int,
                                const void *, Int,
                                const void *, void *, Int);

template <typename Int>
using fortran_dpotrf_fn = void (*)(const char *, const Int *, double *, const Int *, Int *, size_t);

template <typename Int>
using fortran_dtrtri_fn = void (*)(const char *, const char *, const Int *, double *, const Int *, Int *, size_t, size_t);

thread_local bool tl_in_fallback = false;

std::atomic<bool> any_call_intercepted{false};

struct FallbackScope {
    bool prev;
    FallbackScope() : prev(tl_in_fallback) { tl_in_fallback = true; }
    ~FallbackScope() { tl_in_fallback = prev; }
};

struct ShimState {
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    crtblas_ctx_t *ctx = nullptr;
    bool initialized = false;
    bool enabled = true;
    bool verbose = false;
    bool forked_child = false;
    int64_t min_ops = 512LL * 512LL * 512LL; // 134M MACs (~N=512 cube)
    double min_ai = 32.0;                    // Minimum arithmetic intensity (FLOPs/byte) to amortize PCIe
    int64_t min_cholesky = 2048;             // Minimum N for DPOTRF, which sends the matrix both ways
    crtblas_accuracy_t accuracy = CRTBLAS_ACCURACY_ACCURATE;
    bool has_explicit_spread = false;
    uint32_t max_spread = 0u;

    std::atomic<uint64_t> offloaded_calls{0};
    std::atomic<uint64_t> cpu_small_calls{0};
    std::atomic<uint64_t> fallback_calls{0};
    double offloaded_gflops = 0.0; // guarded by mu
    Refusals refusals; // guarded by mu

    void ensure_init_locked() {
        if (initialized) return;
        initialized = true;
        if (const char *e = std::getenv("CRTBLAS_DISABLE")) {
            if (std::strcmp(e, "1") == 0) {
                enabled = false;
                return;
            }
        }
        if (const char *e = std::getenv("CRTBLAS_VERBOSE")) {
            verbose = (std::strcmp(e, "1") == 0);
        }
        if (const char *e = std::getenv("CRTBLAS_MIN_OPS")) {
            long long v = std::atoll(e);
            if (v >= 0) min_ops = v;
        }
        if (const char *e = std::getenv("CRTBLAS_MIN_AI")) {
            double v = std::atof(e);
            if (v >= 0.0) min_ai = v;
        }
        if (const char *e = std::getenv("CRTBLAS_MIN_CHOLESKY")) {
            long long v = std::atoll(e);
            if (v >= 0) min_cholesky = v;
        }
        if (const char *e = std::getenv("CRTBLAS_ACCURACY")) {
            if (std::strcmp(e, "fast") == 0) {
                accuracy = CRTBLAS_ACCURACY_FAST;
            } else if (std::strcmp(e, "accurate") == 0) {
                accuracy = CRTBLAS_ACCURACY_ACCURATE;
            } else if (std::strcmp(e, "strict") == 0) {
                accuracy = CRTBLAS_ACCURACY_STRICT;
            }
        }
        if (const char *e = std::getenv("CRTBLAS_MAX_SPREAD")) {
            has_explicit_spread = true;
            max_spread = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
        }
    }

    // Called only for a product that is large enough to offload: starting Vulkan takes time, and a
    // process that has done it cannot offload in its forked children.
    void ensure_ctx_locked() {
        if (ctx || !enabled) return;
        ctx = crtblas_create(nullptr);
        if (!ctx) {
            enabled = false;
            if (verbose) {
                std::fprintf(stderr, "[crtblas] No suitable Vulkan DP4A device found; using CPU BLAS.\n");
            }
            return;
        }
        crtblas_set_accuracy(ctx, accuracy);
        if (has_explicit_spread) {
            crtblas_set_max_spread(ctx, max_spread);
        }
        if (verbose) {
            const auto *info = crtblas_device_info(ctx);
            const char *aname = (accuracy == CRTBLAS_ACCURACY_STRICT) ? "strict"
                              : (accuracy == CRTBLAS_ACCURACY_ACCURATE) ? "accurate" : "fast";
            if (has_explicit_spread) {
                std::fprintf(stderr, "[crtblas] Active on Vulkan GPU [%u]: %s (min_ops=%lld, accuracy=%s, max_spread=%u)\n",
                             info->index, info->name, static_cast<long long>(min_ops), aname, max_spread);
            } else {
                std::fprintf(stderr, "[crtblas] Active on Vulkan GPU [%u]: %s (min_ops=%lld, accuracy=%s, adaptive_spread)\n",
                             info->index, info->name, static_cast<long long>(min_ops), aname);
            }
        }
    }

    ~ShimState() {
        if (verbose && !forked_child) {
            std::fprintf(stderr,
                         "[crtblas] Summary: offloaded=%llu (%.2f GFLOPs), cpu_small=%llu, safety_fallback=%llu\n",
                         static_cast<unsigned long long>(offloaded_calls.load()),
                         offloaded_gflops,
                         static_cast<unsigned long long>(cpu_small_calls.load()),
                         static_cast<unsigned long long>(fallback_calls.load()));
        }
        // Intentionally skip vkDestroyDevice/vkDestroyInstance during process exit in an
        // LD_PRELOAD DSO: Vulkan/ICD static destructors may already have run. OS reclaims cleanly.
    }
};

ShimState &state() {
    static ShimState s;
    return s;
}

static void atfork_prepare() {
    pthread_mutex_lock(&state().mu);
}

static void atfork_parent() {
    pthread_mutex_unlock(&state().mu);
}

static void atfork_child() {
    auto &st = state();
    st.mu = PTHREAD_MUTEX_INITIALIZER;
    if (!st.ctx) return;
    // Never touch inherited parent Vulkan handles across fork(); disable offload in child.
    st.ctx = nullptr;
    st.enabled = false;
    st.forked_child = true;
}

static void register_atfork_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
    });
}

static const char *library_name(const char *path) {
    const char *slash = std::strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static std::vector<std::string> loaded_libraries() {
    std::vector<std::string> paths;
    dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int {
            const char *path = info->dlpi_name;
            if (path && *path && !std::strstr(library_name(path), "libcrtblas")) {
                static_cast<std::vector<std::string> *>(data)->push_back(path);
            }
            return 0;
        },
        &paths);
    return paths;
}

static void *find_real_sym(const char *name, const void *self_addr) {
    if (void *p = dlsym(RTLD_NEXT, name)) {
        if (p != self_addr) return p;
    }
    // Python extensions (like NumPy's bundled libopenblas64) often dlopen with RTLD_LOCAL,
    // which hides symbols from RTLD_NEXT. Scan already-loaded DSOs with RTLD_NOLOAD.
    Dl_info self_info{};
    const char *self_fname = (dladdr(self_addr, &self_info) && self_info.dli_fname)
                                 ? self_info.dli_fname
                                 : nullptr;

    // Collect the paths first: calling dlopen inside the callback can deadlock with another thread
    // that is loading a library.
    for (const std::string &path : loaded_libraries()) {
        if (self_fname && path == self_fname) continue;
        void *h = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (!h) continue;
        void *fn = dlsym(h, name);
        // Keep the handle open, so that the library cannot be unloaded while its function is cached.
        if (fn && fn != self_addr) return fn;
        dlclose(h);
    }
    return nullptr;
}

template <typename Fn>
static Fn resolve_cached_blas(std::atomic<void *> &cache, const char *name, const void *self_addr) {
    void *p = cache.load(std::memory_order_acquire);
    if (!p) {
        p = find_real_sym(name, self_addr);
        if (p) {
            cache.store(p, std::memory_order_release);
        } else {
            std::fprintf(stderr, "[crtblas] FATAL: unable to resolve underlying BLAS symbol '%s'\n", name);
            std::abort();
        }
    }
    return reinterpret_cast<Fn>(p);
}

static bool parse_trans_char(char c, crtblas_trans_t *out) {
    if (c == 'N' || c == 'n') { *out = CRTBLAS_NO_TRANS; return true; }
    if (c == 'T' || c == 't') { *out = CRTBLAS_TRANS; return true; }
    if (c == 'C' || c == 'c') { *out = CRTBLAS_CONJ_TRANS; return true; }
    return false;
}

static bool parse_uplo_char(char c, crtblas_uplo_t *out) {
    if (c == 'U' || c == 'u') { *out = CRTBLAS_UPPER; return true; }
    if (c == 'L' || c == 'l') { *out = CRTBLAS_LOWER; return true; }
    return false;
}

static bool parse_cblas_trans(int t, crtblas_trans_t *out) {
    if (t == 111) { *out = CRTBLAS_NO_TRANS; return true; }
    if (t == 112) { *out = CRTBLAS_TRANS; return true; }
    if (t == 113) { *out = CRTBLAS_CONJ_TRANS; return true; }
    return false;
}

// Runs `call(ctx, timing)` on the GPU if the product is large enough, and returns whether that worked.
// `macs` counts real multiply-adds, `bytes` the size of all matrices. A Cholesky factorization has its own limit, and
// has nothing to do with refused products.
template <typename Call>
static bool offload(const char *name, int64_t M, int64_t N, int64_t K, bool valid, double macs, double bytes, Call call,
                    bool cholesky = false) {
    if (tl_in_fallback) return false;
    any_call_intercepted.store(true, std::memory_order_relaxed);
    register_atfork_once();

    auto &st = state();
    if (M <= 0 || N <= 0 || K <= 0 || K > 131071 || !valid) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    pthread_mutex_lock(&st.mu);
    st.ensure_init_locked();
    if (!st.enabled) {
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    if (cholesky ? N < st.min_cholesky : macs < static_cast<double>(st.min_ops) || 2.0 * macs / bytes < st.min_ai) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    st.ensure_ctx_locked();
    if (!st.ctx) {
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    if (!cholesky && st.refusals.skip()) {
        st.fallback_calls.fetch_add(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    crtblas_timing_t timing{};
    const crtblas_status_t rc = call(st.ctx, &timing);
    if (rc == CRTBLAS_OK) {
        if (!cholesky) st.refusals.accepted();
        st.offloaded_calls.fetch_add(1, std::memory_order_relaxed);
        st.offloaded_gflops += 2.0 * macs * 1e-9;
        if (st.verbose && cholesky) {
            std::fprintf(stderr, "[crtblas] %s(%lldx%lld) wall=%.3fms\n", name, static_cast<long long>(N),
                         static_cast<long long>(N), timing.total_wall_ms);
        } else if (st.verbose) {
            std::fprintf(stderr,
                         "[crtblas] %s(%lldx%lldx%lld) GPU=%.3fms wall=%.3fms (split=%.2f gemm=%.2f crt=%.2f)\n",
                         name, static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                         timing.total_gpu_ms, timing.total_wall_ms,
                         timing.split_ms, timing.gemm_ms, timing.reconstruct_ms);
        }
        pthread_mutex_unlock(&st.mu);
        return true;
    }

    st.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    if (st.verbose) {
        std::fprintf(stderr,
                     "[crtblas] Fallback to CPU BLAS (%s, rc=%d, flags=0x%x, spread=%u)\n",
                     name, static_cast<int>(rc), timing.flags, timing.max_spread);
    }
    if (!cholesky) st.refusals.refused(rc, timing.flags, st.accuracy, "crtblas");
    pthread_mutex_unlock(&st.mu);
    return false;
}

static bool try_offload(crtblas_layout_t layout, crtblas_trans_t ta, crtblas_trans_t tb,
                        int64_t M, int64_t N, int64_t K,
                        double alpha, const double *A, int64_t lda,
                        const double *B, int64_t ldb,
                        double beta, double *C, int64_t ldc) {
    const double m = static_cast<double>(M), n = static_cast<double>(N), k = static_cast<double>(K);
    return offload("dgemm", M, N, K, alpha != 0.0 && std::isfinite(alpha) && std::isfinite(beta),
                   m * n * k, 8.0 * (m * k + k * n + m * n), [&](crtblas_ctx_t *ctx, crtblas_timing_t *t) {
                       return crtblas_dgemm(ctx, layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, t);
                   });
}

// The CPU computes only one triangle, which takes half as many multiply-adds as DGEMM.
static bool try_offload_dsyrk(crtblas_layout_t layout, crtblas_uplo_t uplo, crtblas_trans_t trans,
                              int64_t N, int64_t K, double alpha, const double *A, int64_t lda,
                              double beta, double *C, int64_t ldc) {
    const double n = static_cast<double>(N), k = static_cast<double>(K);
    return offload("dsyrk", N, N, K, alpha != 0.0 && std::isfinite(alpha) && std::isfinite(beta),
                   0.5 * n * n * k, 8.0 * (n * k + n * n), [&](crtblas_ctx_t *ctx, crtblas_timing_t *t) {
                       return crtblas_dsyrk(ctx, layout, uplo, trans, N, K, alpha, A, lda, beta, C, ldc, t);
                   });
}

static bool try_offload_zgemm(crtblas_layout_t layout, crtblas_trans_t ta, crtblas_trans_t tb,
                              int64_t M, int64_t N, int64_t K,
                              crtblas_c128_t alpha, const crtblas_c128_t *A, int64_t lda,
                              const crtblas_c128_t *B, int64_t ldb,
                              crtblas_c128_t beta, crtblas_c128_t *C, int64_t ldc) {
    const double m = static_cast<double>(M), n = static_cast<double>(N), k = static_cast<double>(K);
    const bool valid = (alpha.re != 0.0 || alpha.im != 0.0) && std::isfinite(alpha.re) && std::isfinite(alpha.im) &&
                       std::isfinite(beta.re) && std::isfinite(beta.im);
    return offload("zgemm", M, N, K, valid,
                   4.0 * m * n * k, 16.0 * (m * k + k * n + m * n), [&](crtblas_ctx_t *ctx, crtblas_timing_t *t) {
                       return crtblas_zgemm(ctx, layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, t);
                   });
}

template <typename Int>
static void fortran_zgemm(std::atomic<void *> &cache, const char *name, const void *self_addr,
                          const char *transa, const char *transb,
                          const Int *m, const Int *n, const Int *k,
                          const crtblas_c128_t *alpha, const crtblas_c128_t *a, const Int *lda,
                          const crtblas_c128_t *b, const Int *ldb,
                          const crtblas_c128_t *beta, crtblas_c128_t *c, const Int *ldc,
                          size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && alpha && beta && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload_zgemm(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                              *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    auto real_fn = resolve_cached_blas<fortran_zgemm_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

template <typename Int>
static void c_zgemm(std::atomic<void *> &cache, const char *name, const void *self_addr,
                    int Order, int TransA, int TransB,
                    Int M, Int N, Int K,
                    const void *alpha, const void *A, Int lda,
                    const void *B, Int ldb,
                    const void *beta, void *C, Int ldc) {
    crtblas_trans_t ta{}, tb{};
    if ((Order == 101 || Order == 102) && alpha && beta &&
        parse_cblas_trans(TransA, &ta) && parse_cblas_trans(TransB, &tb)) {
        crtblas_layout_t lay = (Order == 101) ? CRTBLAS_ROW_MAJOR : CRTBLAS_COL_MAJOR;
        crtblas_c128_t al{}, be{};
        std::memcpy(&al, alpha, sizeof(al));
        std::memcpy(&be, beta, sizeof(be));
        if (try_offload_zgemm(lay, ta, tb, M, N, K, al,
                              static_cast<const crtblas_c128_t *>(A), lda,
                              static_cast<const crtblas_c128_t *>(B), ldb,
                              be, static_cast<crtblas_c128_t *>(C), ldc)) {
            return;
        }
    }
    auto real_fn = resolve_cached_blas<cblas_zgemm_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename Int>
static void fortran_dgemm(std::atomic<void *> &cache, const char *name, const void *self_addr,
                          const char *transa, const char *transb,
                          const Int *m, const Int *n, const Int *k,
                          const double *alpha, const double *a, const Int *lda,
                          const double *b, const Int *ldb,
                          const double *beta, double *c, const Int *ldc,
                          size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    auto real_fn = resolve_cached_blas<fortran_dgemm_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

template <typename Int>
static void c_dgemm(std::atomic<void *> &cache, const char *name, const void *self_addr,
                    int Order, int TransA, int TransB,
                    Int M, Int N, Int K,
                    double alpha, const double *A, Int lda,
                    const double *B, Int ldb,
                    double beta, double *C, Int ldc) {
    if ((Order == 101 || Order == 102) &&
        (TransA == 111 || TransA == 112 || TransA == 113) &&
        (TransB == 111 || TransB == 112 || TransB == 113)) {
        crtblas_layout_t lay = (Order == 101) ? CRTBLAS_ROW_MAJOR : CRTBLAS_COL_MAJOR;
        crtblas_trans_t ta = (TransA == 111) ? CRTBLAS_NO_TRANS : CRTBLAS_TRANS;
        crtblas_trans_t tb = (TransB == 111) ? CRTBLAS_NO_TRANS : CRTBLAS_TRANS;
        if (try_offload(lay, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)) {
            return;
        }
    }
    auto real_fn = resolve_cached_blas<cblas_dgemm_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

template <typename Int>
static void fortran_dsyrk(std::atomic<void *> &cache, const char *name, const void *self_addr,
                          const char *uplo, const char *trans, const Int *n, const Int *k,
                          const double *alpha, const double *a, const Int *lda,
                          const double *beta, double *c, const Int *ldc, size_t len_u, size_t len_t) {
    crtblas_uplo_t ul{};
    crtblas_trans_t tr{};
    if (uplo && trans && parse_uplo_char(*uplo, &ul) && parse_trans_char(*trans, &tr)) {
        if (try_offload_dsyrk(CRTBLAS_COL_MAJOR, ul, tr, *n, *k, *alpha, a, *lda, *beta, c, *ldc)) return;
    }
    auto real_fn = resolve_cached_blas<fortran_dsyrk_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(uplo, trans, n, k, alpha, a, lda, beta, c, ldc, len_u, len_t);
}

template <typename Int>
static void c_dsyrk(std::atomic<void *> &cache, const char *name, const void *self_addr,
                    int Order, int Uplo, int Trans, Int N, Int K, double alpha, const double *A, Int lda,
                    double beta, double *C, Int ldc) {
    crtblas_trans_t tr{};
    if ((Order == 101 || Order == 102) && (Uplo == 121 || Uplo == 122) && parse_cblas_trans(Trans, &tr)) {
        if (try_offload_dsyrk(static_cast<crtblas_layout_t>(Order), static_cast<crtblas_uplo_t>(Uplo), tr,
                              N, K, alpha, A, lda, beta, C, ldc)) {
            return;
        }
    }
    auto real_fn = resolve_cached_blas<cblas_dsyrk_fn<Int>>(cache, name, self_addr);
    FallbackScope guard;
    real_fn(Order, Uplo, Trans, N, K, alpha, A, lda, beta, C, ldc);
}

// The GPU does the products. The program's own LAPACK factors and inverts the small blocks on the diagonal.
template <typename Int>
static void fortran_dpotrf(std::atomic<void *> &cache, std::atomic<void *> &trtri_cache, const char *name,
                           const char *trtri_name, const void *self_addr, const char *uplo, const Int *n, double *a,
                           const Int *lda, Int *info, size_t len_u) {
    auto real_fn = resolve_cached_blas<fortran_dpotrf_fn<Int>>(cache, name, self_addr);
    crtblas_uplo_t ul{};
    if (!tl_in_fallback && uplo && n && a && lda && info && parse_uplo_char(*uplo, &ul)) {
        const double size = static_cast<double>(*n);
        bool started = false;
        const bool done = offload("dpotrf", *n, *n, *n, *lda >= *n, size * size * size / 6.0, 8.0 * size * size,
                                  [&](crtblas_ctx_t *ctx, crtblas_timing_t *t) {
            if (!trtri_cache.load(std::memory_order_acquire)) {
                trtri_cache.store(find_real_sym(trtri_name, self_addr), std::memory_order_release);
            }
            const auto trtri = reinterpret_cast<fortran_dtrtri_fn<Int>>(trtri_cache.load(std::memory_order_acquire));
            if (!trtri) return CRTBLAS_ERR_FALLBACK;
            FallbackScope guard; // LAPACK may call DGEMM or DSYRK, which must not wait for this call to end
            const auto factor = [&](int64_t w, int64_t ld, double *l, double *v) {
                started = true;
                const Int size_w = static_cast<Int>(w), size_ld = static_cast<Int>(ld);
                Int failed = 0;
                real_fn(uplo, &size_w, l, &size_ld, &failed, 1);
                if (failed != 0) return false;
                std::memcpy(v, l, static_cast<size_t>(w * ld) * sizeof(double));
                trtri(uplo, "N", &size_w, v, &size_ld, &failed, 1, 1);
                return failed == 0;
            };
            return crtblas_cholesky(ctx, ul == CRTBLAS_UPPER, *n, a, *lda, factor, t);
        }, true);
        if (done) {
            *info = 0;
            return;
        }
        if (started) {
            // Let LAPACK settle borderline pivots with its own DGEMM and DSYRK on the original matrix.
            FallbackScope guard;
            return real_fn(uplo, n, a, lda, info, len_u);
        }
    }
    // For calls that bypassed the factorization, LAPACK's DGEMM and DSYRK can still use the GPU.
    real_fn(uplo, n, a, lda, info, len_u);
}

// Without this notice, a program whose BLAS uses other names would run entirely on the CPU with no
// sign that the shim did nothing. Programs that load no BLAS, such as subprocesses, stay silent.
struct UnusedNotice {
    bool verbose;
    UnusedNotice() {
        const char *e = std::getenv("CRTBLAS_VERBOSE");
        verbose = e && std::strcmp(e, "1") == 0;
    }
    ~UnusedNotice() {
        if (!verbose || any_call_intercepted.load()) return;
        for (const std::string &path : loaded_libraries()) {
            const char *file = library_name(path.c_str());
            if (std::strstr(file, "blas") || std::strstr(file, "mkl")) {
                std::fprintf(stderr, "[crtblas] %s loaded %s, but no DGEMM, DSYRK, ZGEMM or DPOTRF call was intercepted\n",
                             program_invocation_short_name, file);
                return;
            }
        }
    }
} unused_notice;

} // namespace

#define DEFINE_FORTRAN_DGEMM(name, Int)                                                            \
    void name(const char *transa, const char *transb, const Int *m, const Int *n, const Int *k,    \
              const double *alpha, const double *a, const Int *lda, const double *b,               \
              const Int *ldb, const double *beta, double *c, const Int *ldc,                       \
              size_t len_a, size_t len_b) {                                                        \
        static std::atomic<void *> cache{nullptr};                                                 \
        fortran_dgemm<Int>(cache, #name, reinterpret_cast<const void *>(&name), transa, transb,    \
                           m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);            \
    }

#define DEFINE_CBLAS_DGEMM(name, Int)                                                              \
    void name(int Order, int TransA, int TransB, Int M, Int N, Int K, double alpha,                \
              const double *A, Int lda, const double *B, Int ldb, double beta, double *C, Int ldc) { \
        static std::atomic<void *> cache{nullptr};                                                 \
        c_dgemm<Int>(cache, #name, reinterpret_cast<const void *>(&name), Order, TransA, TransB,   \
                     M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);                                \
    }

#define DEFINE_FORTRAN_DSYRK(name, Int)                                                            \
    void name(const char *uplo, const char *trans, const Int *n, const Int *k, const double *alpha, \
              const double *a, const Int *lda, const double *beta, double *c, const Int *ldc,      \
              size_t len_u, size_t len_t) {                                                        \
        static std::atomic<void *> cache{nullptr};                                                 \
        fortran_dsyrk<Int>(cache, #name, reinterpret_cast<const void *>(&name), uplo, trans,       \
                           n, k, alpha, a, lda, beta, c, ldc, len_u, len_t);                       \
    }

#define DEFINE_CBLAS_DSYRK(name, Int)                                                              \
    void name(int Order, int Uplo, int Trans, Int N, Int K, double alpha, const double *A,         \
              Int lda, double beta, double *C, Int ldc) {                                          \
        static std::atomic<void *> cache{nullptr};                                                 \
        c_dsyrk<Int>(cache, #name, reinterpret_cast<const void *>(&name), Order, Uplo, Trans,      \
                     N, K, alpha, A, lda, beta, C, ldc);                                           \
    }

#define DEFINE_FORTRAN_ZGEMM(name, Int)                                                            \
    void name(const char *transa, const char *transb, const Int *m, const Int *n, const Int *k,    \
              const crtblas_c128_t *alpha, const crtblas_c128_t *a, const Int *lda,                \
              const crtblas_c128_t *b, const Int *ldb, const crtblas_c128_t *beta,                 \
              crtblas_c128_t *c, const Int *ldc, size_t len_a, size_t len_b) {                     \
        static std::atomic<void *> cache{nullptr};                                                 \
        fortran_zgemm<Int>(cache, #name, reinterpret_cast<const void *>(&name), transa, transb,    \
                           m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);            \
    }

#define DEFINE_CBLAS_ZGEMM(name, Int)                                                              \
    void name(int Order, int TransA, int TransB, Int M, Int N, Int K, const void *alpha,           \
              const void *A, Int lda, const void *B, Int ldb, const void *beta, void *C, Int ldc) { \
        static std::atomic<void *> cache{nullptr};                                                 \
        c_zgemm<Int>(cache, #name, reinterpret_cast<const void *>(&name), Order, TransA, TransB,   \
                     M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);                                \
    }

#define DEFINE_FORTRAN_DPOTRF(name, trtri, Int)                                                    \
    void name(const char *uplo, const Int *n, double *a, const Int *lda, Int *info, size_t len_u) { \
        static std::atomic<void *> cache{nullptr}, trtri_cache{nullptr};                           \
        fortran_dpotrf<Int>(cache, trtri_cache, #name, #trtri, reinterpret_cast<const void *>(&name), \
                            uplo, n, a, lda, info, len_u);                                         \
    }

extern "C" {

// Standard BLAS, and ILP64 OpenBLAS with the 64_ suffix (older NumPy wheels).
DEFINE_FORTRAN_DGEMM(dgemm_, int)
DEFINE_CBLAS_DGEMM(cblas_dgemm, int)
DEFINE_FORTRAN_DGEMM(dgemm_64_, int64_t)
DEFINE_CBLAS_DGEMM(cblas_dgemm64_, int64_t)
DEFINE_FORTRAN_DSYRK(dsyrk_, int)
DEFINE_CBLAS_DSYRK(cblas_dsyrk, int)
DEFINE_FORTRAN_DSYRK(dsyrk_64_, int64_t)
DEFINE_CBLAS_DSYRK(cblas_dsyrk64_, int64_t)
DEFINE_FORTRAN_ZGEMM(zgemm_, int)
DEFINE_CBLAS_ZGEMM(cblas_zgemm, int)
DEFINE_FORTRAN_ZGEMM(zgemm_64_, int64_t)
DEFINE_CBLAS_ZGEMM(cblas_zgemm64_, int64_t)
DEFINE_FORTRAN_DPOTRF(dpotrf_, dtrtri_, int)
DEFINE_FORTRAN_DPOTRF(dpotrf_64_, dtrtri_64_, int64_t)

// The OpenBLAS builds bundled with newer NumPy and SciPy wheels.
DEFINE_FORTRAN_DGEMM(scipy_dgemm_, int)
DEFINE_CBLAS_DGEMM(scipy_cblas_dgemm, int)
DEFINE_FORTRAN_DGEMM(scipy_dgemm_64_, int64_t)
DEFINE_CBLAS_DGEMM(scipy_cblas_dgemm64_, int64_t)
DEFINE_FORTRAN_DSYRK(scipy_dsyrk_, int)
DEFINE_CBLAS_DSYRK(scipy_cblas_dsyrk, int)
DEFINE_FORTRAN_DSYRK(scipy_dsyrk_64_, int64_t)
DEFINE_CBLAS_DSYRK(scipy_cblas_dsyrk64_, int64_t)
DEFINE_FORTRAN_ZGEMM(scipy_zgemm_, int)
DEFINE_CBLAS_ZGEMM(scipy_cblas_zgemm, int)
DEFINE_FORTRAN_ZGEMM(scipy_zgemm_64_, int64_t)
DEFINE_CBLAS_ZGEMM(scipy_cblas_zgemm64_, int64_t)
DEFINE_FORTRAN_DPOTRF(scipy_dpotrf_, scipy_dtrtri_, int)
DEFINE_FORTRAN_DPOTRF(scipy_dpotrf_64_, scipy_dtrtri_64_, int64_t)

} // extern "C"
