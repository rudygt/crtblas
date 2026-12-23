// Drop-in BLAS / LD_PRELOAD interceptor for crtblas.
// Intercepts both LP64 (dgemm_, cblas_dgemm) and ILP64 (dgemm_64_, cblas_dgemm64_)
// calls, routing large dense DGEMMs to Vulkan Ozaki-II and transparently falling back
// to the underlying CPU BLAS for small shapes, non-finite inputs, or safety-guard triggers.

#include "crtblas.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <mutex>
#include <pthread.h>

namespace {

// Fortran BLAS ABI (gfortran / OpenBLAS / Netlib) includes trailing hidden char lengths.
using dgemm_lp64_fn = void (*)(const char *, const char *,
                               const int *, const int *, const int *,
                               const double *, const double *, const int *,
                               const double *, const int *,
                               const double *, double *, const int *,
                               size_t, size_t);

using dgemm_ilp64_fn = void (*)(const char *, const char *,
                                const int64_t *, const int64_t *, const int64_t *,
                                const double *, const double *, const int64_t *,
                                const double *, const int64_t *,
                                const double *, double *, const int64_t *,
                                size_t, size_t);

using cblas_dgemm_lp64_fn = void (*)(int, int, int,
                                     int, int, int,
                                     double, const double *, int,
                                     const double *, int,
                                     double, double *, int);

using cblas_dgemm_ilp64_fn = void (*)(int, int, int,
                                      int64_t, int64_t, int64_t,
                                      double, const double *, int64_t,
                                      const double *, int64_t,
                                      double, double *, int64_t);

thread_local bool tl_in_fallback = false;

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
    crtblas_accuracy_t accuracy = CRTBLAS_ACCURACY_ACCURATE;
    bool has_explicit_spread = false;
    uint32_t max_spread = 0u;

    std::atomic<uint64_t> offloaded_calls{0};
    std::atomic<uint64_t> cpu_small_calls{0};
    std::atomic<uint64_t> fallback_calls{0};
    double offloaded_gflops = 0.0; // guarded by mu

    void ensure_init_locked() {
        if (initialized) return;
        initialized = true;
        if (forked_child) {
            enabled = false;
            return;
        }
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
    // Never touch inherited parent Vulkan handles across fork(); disable offload in child.
    st.mu = PTHREAD_MUTEX_INITIALIZER;
    st.ctx = nullptr;
    st.initialized = true;
    st.enabled = false;
    st.forked_child = true;
}

static void register_atfork_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
    });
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

    struct Search {
        const char *sym;
        const void *self_addr;
        const char *self_fname;
        void *found;
    } ctx{name, self_addr, self_fname, nullptr};

    dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int {
            auto *s = static_cast<Search *>(data);
            if (!info->dlpi_name || info->dlpi_name[0] == '\0') return 0;
            if (s->self_fname && std::strcmp(info->dlpi_name, s->self_fname) == 0) return 0;
            if (std::strstr(info->dlpi_name, "libcrtblas") != nullptr) return 0;
            void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) return 0;
            void *fn = dlsym(h, s->sym);
            dlclose(h);
            if (fn && fn != s->self_addr) {
                s->found = fn;
                return 1;
            }
            return 0;
        },
        &ctx);
    return ctx.found;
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
    if (c == 'T' || c == 't' || c == 'C' || c == 'c') { *out = CRTBLAS_TRANS; return true; }
    return false;
}

static bool try_offload(crtblas_layout_t layout, crtblas_trans_t ta, crtblas_trans_t tb,
                        int64_t M, int64_t N, int64_t K,
                        double alpha, const double *A, int64_t lda,
                        const double *B, int64_t ldb,
                        double beta, double *C, int64_t ldc) {
    if (tl_in_fallback) return false;
    register_atfork_once();

    auto &st = state();
    if (M <= 0 || N <= 0 || K <= 0 || alpha == 0.0 || K > 131071 ||
        !std::isfinite(alpha) || !std::isfinite(beta)) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    pthread_mutex_lock(&st.mu);
    st.ensure_init_locked();
    if (!st.enabled || !st.ctx) {
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    double ops = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    double bytes = 8.0 * (static_cast<double>(M) * static_cast<double>(K) +
                          static_cast<double>(K) * static_cast<double>(N) +
                          static_cast<double>(M) * static_cast<double>(N));
    double ai = (bytes > 0.0) ? (2.0 * ops / bytes) : 0.0;
    if (ops < static_cast<double>(st.min_ops) || ai < st.min_ai) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    crtblas_timing_t timing{};
    crtblas_status_t rc = crtblas_dgemm(
        st.ctx, layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, &timing);
    if (rc == CRTBLAS_OK) {
        st.offloaded_calls.fetch_add(1, std::memory_order_relaxed);
        st.offloaded_gflops += (2.0 * ops * 1e-9);
        if (st.verbose) {
            std::fprintf(stderr,
                         "[crtblas] dgemm(%lldx%lldx%lld) GPU=%.3fms wall=%.3fms (split=%.2f gemm=%.2f crt=%.2f)\n",
                         static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                         timing.total_gpu_ms, timing.total_wall_ms,
                         timing.split_ms, timing.gemm_ms, timing.reconstruct_ms);
        }
        pthread_mutex_unlock(&st.mu);
        return true;
    }

    st.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    if (st.verbose) {
        std::fprintf(stderr,
                     "[crtblas] Fallback to CPU BLAS (rc=%d, flags=0x%x, spread=%u)\n",
                     static_cast<int>(rc), timing.flags, timing.max_spread);
    }
    pthread_mutex_unlock(&st.mu);
    return false;
}

} // namespace

extern "C" {

// --- Standard LP64 Fortran BLAS ---
void dgemm_(const char *transa, const char *transb,
            const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb,
            const double *beta, double *c, const int *ldc,
            size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static std::atomic<void *> cache{nullptr};
    auto real_fn = resolve_cached_blas<dgemm_lp64_fn>(cache, "dgemm_", reinterpret_cast<const void *>(&dgemm_));
    FallbackScope guard;
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

// --- Standard LP64 CBLAS ---
void cblas_dgemm(int Order, int TransA, int TransB,
                 int M, int N, int K,
                 double alpha, const double *A, int lda,
                 const double *B, int ldb,
                 double beta, double *C, int ldc) {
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
    static std::atomic<void *> cache{nullptr};
    auto real_fn = resolve_cached_blas<cblas_dgemm_lp64_fn>(
        cache, "cblas_dgemm", reinterpret_cast<const void *>(&cblas_dgemm));
    FallbackScope guard;
    real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

// --- ILP64 Fortran BLAS (NumPy / OpenBLAS64) ---
void dgemm_64_(const char *transa, const char *transb,
               const int64_t *m, const int64_t *n, const int64_t *k,
               const double *alpha, const double *a, const int64_t *lda,
               const double *b, const int64_t *ldb,
               const double *beta, double *c, const int64_t *ldc,
               size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static std::atomic<void *> cache{nullptr};
    auto real_fn = resolve_cached_blas<dgemm_ilp64_fn>(
        cache, "dgemm_64_", reinterpret_cast<const void *>(&dgemm_64_));
    FallbackScope guard;
    real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

// --- ILP64 CBLAS (NumPy / OpenBLAS64) ---
void cblas_dgemm64_(int Order, int TransA, int TransB,
                    int64_t M, int64_t N, int64_t K,
                    double alpha, const double *A, int64_t lda,
                    const double *B, int64_t ldb,
                    double beta, double *C, int64_t ldc) {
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
    static std::atomic<void *> cache{nullptr};
    auto real_fn = resolve_cached_blas<cblas_dgemm_ilp64_fn>(
        cache, "cblas_dgemm64_", reinterpret_cast<const void *>(&cblas_dgemm64_));
    FallbackScope guard;
    real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

} // extern "C"
