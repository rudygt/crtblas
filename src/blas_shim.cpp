// Drop-in BLAS / LD_PRELOAD / FlexiBLAS interceptor for crtblas.
// Intercepts both LP64 (dgemm_, cblas_dgemm) and ILP64 (dgemm_64_, cblas_dgemm64_)
// calls, routing large dense DGEMMs to Vulkan Ozaki-II and transparently falling back
// to the underlying CPU BLAS for small shapes or safety-guard triggers.

#include "crtblas.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <mutex>
#include <string>

namespace {

using dgemm_lp64_fn = void (*)(const char *, const char *,
                               const int *, const int *, const int *,
                               const double *, const double *, const int *,
                               const double *, const int *,
                               const double *, double *, const int *);

using dgemm_ilp64_fn = void (*)(const char *, const char *,
                                const int64_t *, const int64_t *, const int64_t *,
                                const double *, const double *, const int64_t *,
                                const double *, const int64_t *,
                                const double *, double *, const int64_t *);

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

struct ShimState {
    std::mutex mu;
    crtblas_ctx_t *ctx = nullptr;
    bool initialized = false;
    bool enabled = true;
    bool verbose = false;
    int64_t min_ops = 512LL * 512LL * 512LL; // 134M MACs (~N=512 cube)
    uint32_t max_spread = 48u;               // safety guard: fall back if intra-row spread > 2^48

    std::atomic<uint64_t> offloaded_calls{0};
    std::atomic<uint64_t> cpu_small_calls{0};
    std::atomic<uint64_t> fallback_calls{0};
    std::atomic<double>   offloaded_gflops{0.0};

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
        if (const char *e = std::getenv("CRTBLAS_MAX_SPREAD")) {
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
        crtblas_set_max_spread(ctx, max_spread);
        if (verbose) {
            const auto *info = crtblas_device_info(ctx);
            std::fprintf(stderr, "[crtblas] Active on Vulkan GPU [%u]: %s (min_ops=%lld, max_spread=%u)\n",
                         info->index, info->name, static_cast<long long>(min_ops), max_spread);
        }
    }

    ~ShimState() {
        if (verbose) {
            std::fprintf(stderr,
                         "[crtblas] Summary: offloaded=%llu (%.2f GFLOPs), cpu_small=%llu, safety_fallback=%llu\n",
                         static_cast<unsigned long long>(offloaded_calls.load()),
                         offloaded_gflops.load(),
                         static_cast<unsigned long long>(cpu_small_calls.load()),
                         static_cast<unsigned long long>(fallback_calls.load()));
        }
        if (ctx) {
            crtblas_destroy(ctx);
            ctx = nullptr;
        }
    }
};

ShimState &state() {
    static ShimState s;
    return s;
}

static void *find_real_sym(const char *name) {
    if (void *p = dlsym(RTLD_NEXT, name)) return p;
    // Python extensions (like NumPy's bundled libopenblas64) often dlopen with RTLD_LOCAL,
    // which hides symbols from RTLD_NEXT. Scan already-loaded DSOs with RTLD_NOLOAD.
    struct Search {
        const char *sym;
        void *found;
    } ctx{name, nullptr};

    dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int {
            auto *s = static_cast<Search *>(data);
            if (!info->dlpi_name || info->dlpi_name[0] == '\0') return 0;
            if (std::strstr(info->dlpi_name, "libcrtblas") != nullptr) return 0;
            void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) return 0;
            void *fn = dlsym(h, s->sym);
            dlclose(h);
            if (fn) {
                s->found = fn;
                return 1;
            }
            return 0;
        },
        &ctx);
    return ctx.found;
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
    auto &st = state();
    if (M <= 0 || N <= 0 || K <= 0 || alpha == 0.0 || K > 131071) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    std::lock_guard<std::mutex> lock(st.mu);
    st.ensure_init_locked();
    if (!st.enabled || !st.ctx) return false;

    double ops = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    if (ops < static_cast<double>(st.min_ops)) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    crtblas_timing_t timing{};
    crtblas_status_t rc = crtblas_dgemm(
        st.ctx, layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, &timing);
    if (rc == CRTBLAS_OK) {
        st.offloaded_calls.fetch_add(1, std::memory_order_relaxed);
        double cur = st.offloaded_gflops.load(std::memory_order_relaxed);
        st.offloaded_gflops.store(cur + (2.0 * ops * 1e-9), std::memory_order_relaxed);
        if (st.verbose) {
            std::fprintf(stderr,
                         "[crtblas] dgemm(%lldx%lldx%lld) GPU=%.3fms wall=%.3fms (split=%.2f gemm=%.2f crt=%.2f)\n",
                         static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                         timing.total_gpu_ms, timing.total_wall_ms,
                         timing.split_ms, timing.gemm_ms, timing.reconstruct_ms);
        }
        return true;
    }

    st.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    if (st.verbose) {
        std::fprintf(stderr,
                     "[crtblas] Fallback to CPU BLAS (rc=%d, flags=0x%x, spread=%u)\n",
                     static_cast<int>(rc), timing.flags, timing.max_spread);
    }
    return false;
}

} // namespace

extern "C" {

// --- Standard LP64 Fortran BLAS ---
void dgemm_(const char *transa, const char *transb,
            const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb,
            const double *beta, double *c, const int *ldc) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static auto real_fn = reinterpret_cast<dgemm_lp64_fn>(find_real_sym("dgemm_"));
    if (real_fn) {
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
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
    static auto real_fn = reinterpret_cast<cblas_dgemm_lp64_fn>(find_real_sym("cblas_dgemm"));
    if (real_fn) {
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

// --- ILP64 Fortran BLAS (NumPy / OpenBLAS64) ---
void dgemm_64_(const char *transa, const char *transb,
               const int64_t *m, const int64_t *n, const int64_t *k,
               const double *alpha, const double *a, const int64_t *lda,
               const double *b, const int64_t *ldb,
               const double *beta, double *c, const int64_t *ldc) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static auto real_fn = reinterpret_cast<dgemm_ilp64_fn>(find_real_sym("dgemm_64_"));
    if (real_fn) {
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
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
    static auto real_fn = reinterpret_cast<cblas_dgemm_ilp64_fn>(find_real_sym("cblas_dgemm64_"));
    if (real_fn) {
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

// --- FlexiBLAS hook / backend metadata symbols ---
int flexiblas_init(void) {
    auto &st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.ensure_init_locked();
    return 0;
}

void flexiblas_exit(void) {
    // Cleanup handled by static destructor
}

} // extern "C"
