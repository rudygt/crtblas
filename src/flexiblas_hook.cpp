// Official FlexiBLAS Hook Plugin for crtblas (supports both LP64 and ILP64 builds).
// Compile with -DFLEXIBLAS_INTEGER8 for libflexiblas_hook_crtblas64.so (ILP64).
//
// Usage with FlexiBLAS:
//   1. Copy libflexiblas_hook_crtblas.so into FlexiBLAS's hook directory (or set FLEXIBLAS_LIBRARY_PATH)
//   2. Run with: FLEXIBLAS_HOOK=CRTBLAS ./your_app
//      or configure in ~/.flexiblasrc with hooks_enabled = CRTBLAS and a [HOOK-CRTBLAS] section.
//   ILP64 FlexiBLAS uses FLEXIBLAS64_HOOK=CRTBLAS64, ~/.flexiblas64rc and [HOOK-CRTBLAS64].
//
// Compatible with FlexiBLAS 3.x hook ABI (flexiblas_register, flexiblas_options,
// __flexiblas_hook_initialize, __flexiblas_hook_finalize, hook_dgemm, hook_cblas_dgemm).

#include "crtblas.h"
#include "refusals.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <vector>

#ifdef FLEXIBLAS_INTEGER8
using fb_int = int64_t;
#define HOOK_NAME_STR "CRTBLAS64"
#define HOOK_CFG_STR  "CRTBLAS64"
#else
using fb_int = int;
#define HOOK_NAME_STR "CRTBLAS"
#define HOOK_CFG_STR  "CRTBLAS"
#endif

extern "C" {

// Exact FlexiBLAS 3.x hook registration ABI structs (from flexiblas_backend.h)
typedef struct _flexiblas_hook_register_t {
    const char *name;
    const char *cfg_name;
    const char *desc;
    const char *authors;
} flexiblas_hook_register_t;

typedef enum {
    FLEXIBLAS_OPTIONS_INT    = 0,
    FLEXIBLAS_OPTIONS_STRING = 1,
    FLEXIBLAS_OPTIONS_FLOAT  = 2
} flexiblas_option_type_t;

typedef struct _flexiblas_option_t {
    const char *name;
    const char *desc;
    flexiblas_option_type_t type;
    const char *def;
} flexiblas_option_t;

flexiblas_option_t flexiblas_options[] = {
    {"device",     "Vulkan device index or name substring (default: auto)",          FLEXIBLAS_OPTIONS_STRING, ""},
    {"accuracy",   "Accuracy mode: fast, accurate, or strict (default: accurate)",   FLEXIBLAS_OPTIONS_STRING, "accurate"},
    {"min_ops",    "Minimum number of real multiply-adds to offload (default: 134217728)", FLEXIBLAS_OPTIONS_INT,    "134217728"},
    {"min_ai",     "Minimum arithmetic intensity FLOPs/byte (default: 32)",          FLEXIBLAS_OPTIONS_INT,    "32"},
    {"max_spread", "Optional explicit max row/col exponent spread (-1 = adaptive)",  FLEXIBLAS_OPTIONS_INT,    "-1"},
    {"verbose",    "Print offload timings and exit summary (0 or 1)",                FLEXIBLAS_OPTIONS_INT,    "0"},
    {nullptr,      nullptr,                                                          FLEXIBLAS_OPTIONS_INT,    nullptr}
};

flexiblas_hook_register_t flexiblas_register = {
    HOOK_NAME_STR,
    HOOK_CFG_STR,
    "Vulkan 1.3 Ozaki Scheme II FP64 DGEMM, DSYRK and ZGEMM offload hook (CRTBLAS)",
    "Rudy Alvarez"
};

} // extern "C"

namespace {

using chain_dgemm_fn = void (*)(void *, void *, void *, void *, void *,
                                void *, void *, void *, void *, void *,
                                void *, void *, void *, size_t, size_t);

using chain_dsyrk_fn = void (*)(void *, void *, void *, void *, void *, void *,
                                void *, void *, void *, void *, size_t, size_t);

using fb_mgmt_fn = void *(*)(void);
using fb_opt_int_fn = int (*)(void *, const char *, const char *, int *);
using fb_opt_str_fn = int (*)(void *, const char *, const char *, char *);

thread_local bool tl_in_chain = false;

struct ChainGuard {
    bool prev;
    ChainGuard() : prev(tl_in_chain) { tl_in_chain = true; }
    ~ChainGuard() { tl_in_chain = prev; }
};

struct HookState {
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    crtblas_ctx_t *ctx = nullptr;
    bool initialized = false;
    bool enabled = true;
    bool verbose = false;
    bool forked_child = false;
    int64_t min_ops = 512LL * 512LL * 512LL;
    double min_ai = 32.0;
    crtblas_accuracy_t accuracy = CRTBLAS_ACCURACY_ACCURATE;
    bool has_explicit_spread = false;
    uint32_t max_spread = 0u;

    std::atomic<uint64_t> offloaded_calls{0};
    std::atomic<uint64_t> cpu_small_calls{0};
    std::atomic<uint64_t> fallback_calls{0};
    double offloaded_gflops = 0.0;
    Refusals refusals;

    void read_flexiblas_config(std::string &dev_spec) {
        auto get_mgmt = reinterpret_cast<fb_mgmt_fn>(dlsym(RTLD_DEFAULT, "flexiblas_mgmt"));
        auto get_int  = reinterpret_cast<fb_opt_int_fn>(dlsym(RTLD_DEFAULT, "flexiblas_mgmt_hook_option_get_int"));
        auto get_str  = reinterpret_cast<fb_opt_str_fn>(dlsym(RTLD_DEFAULT, "flexiblas_mgmt_hook_option_get_string"));
        if (!get_mgmt || !get_int || !get_str) return;
        void *cfg = get_mgmt();
        if (!cfg) return;

        // FlexiBLAS zero-fills FLEXIBLAS_MGMT_MAX_BUFFER_LEN (32 KiB) bytes of this buffer,
        // however short the value is, so a smaller one is overrun.
        std::vector<char> buf(32 * 1024, '\0');
        if (get_str(cfg, HOOK_CFG_STR, "device", buf.data()) == 0 && buf[0] != '\0') {
            dev_spec = buf.data();
        }
        buf[0] = '\0';
        if (get_str(cfg, HOOK_CFG_STR, "accuracy", buf.data()) == 0) {
            if (std::strcmp(buf.data(), "fast") == 0) accuracy = CRTBLAS_ACCURACY_FAST;
            else if (std::strcmp(buf.data(), "strict") == 0) accuracy = CRTBLAS_ACCURACY_STRICT;
            else if (std::strcmp(buf.data(), "accurate") == 0) accuracy = CRTBLAS_ACCURACY_ACCURATE;
        }
        int iv = 0;
        if (get_int(cfg, HOOK_CFG_STR, "min_ops", &iv) == 0 && iv >= 0) {
            min_ops = iv;
        }
        if (get_int(cfg, HOOK_CFG_STR, "min_ai", &iv) == 0 && iv >= 0) {
            min_ai = static_cast<double>(iv);
        }
        if (get_int(cfg, HOOK_CFG_STR, "max_spread", &iv) == 0 && iv >= 0) {
            has_explicit_spread = true;
            max_spread = static_cast<uint32_t>(iv);
        }
        if (get_int(cfg, HOOK_CFG_STR, "verbose", &iv) == 0) {
            verbose = (iv != 0);
        }
    }

    void ensure_init_locked() {
        if (initialized) return;
        initialized = true;
        if (forked_child) {
            enabled = false;
            return;
        }

        std::string dev_spec;
        read_flexiblas_config(dev_spec);

        // Environment variables override FlexiBLAS config
        if (const char *e = std::getenv("CRTBLAS_DISABLE")) {
            if (std::strcmp(e, "1") == 0) {
                enabled = false;
                return;
            }
        }
        if (const char *e = std::getenv("CRTBLAS_DEVICE")) {
            if (e[0] != '\0') dev_spec = e;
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
            if (std::strcmp(e, "fast") == 0) accuracy = CRTBLAS_ACCURACY_FAST;
            else if (std::strcmp(e, "strict") == 0) accuracy = CRTBLAS_ACCURACY_STRICT;
            else if (std::strcmp(e, "accurate") == 0) accuracy = CRTBLAS_ACCURACY_ACCURATE;
        }
        if (const char *e = std::getenv("CRTBLAS_MAX_SPREAD")) {
            has_explicit_spread = true;
            max_spread = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
        }

        ctx = crtblas_create(dev_spec.empty() ? nullptr : dev_spec.c_str());
        if (!ctx) {
            enabled = false;
            if (verbose) {
                std::fprintf(stderr, "[flexiblas-crtblas] No suitable Vulkan DP4A device; chaining to backend.\n");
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
            std::fprintf(stderr, "[flexiblas-crtblas] Active on Vulkan GPU [%u]: %s (min_ops=%lld, accuracy=%s)\n",
                         info->index, info->name, static_cast<long long>(min_ops), aname);
        }
    }
};

HookState &state() {
    static HookState s;
    return s;
}

static void atfork_prepare() { pthread_mutex_lock(&state().mu); }
static void atfork_parent()  { pthread_mutex_unlock(&state().mu); }
static void atfork_child() {
    auto &st = state();
    st.mu = PTHREAD_MUTEX_INITIALIZER;
    st.ctx = nullptr;
    st.initialized = true;
    st.enabled = false;
    st.forked_child = true;
}

static void register_atfork_once() {
    static std::once_flag once;
    std::call_once(once, []() { pthread_atfork(atfork_prepare, atfork_parent, atfork_child); });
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

// Runs `call(ctx, timing)` on the GPU if the product is large enough, and returns whether that worked.
// `macs` counts real multiply-adds, `bytes` the size of all matrices.
template <typename Call>
static bool offload(const char *name, int64_t M, int64_t N, int64_t K, bool valid, double macs, double bytes, Call call) {
    if (tl_in_chain) return false;
    register_atfork_once();

    auto &st = state();
    if (M <= 0 || N <= 0 || K <= 0 || K > 131071 || !valid) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    pthread_mutex_lock(&st.mu);
    st.ensure_init_locked();
    if (!st.enabled || !st.ctx) {
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    if (macs < static_cast<double>(st.min_ops) || 2.0 * macs / bytes < st.min_ai) {
        st.cpu_small_calls.fetch_add(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    if (st.refusals.skip()) {
        st.fallback_calls.fetch_add(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&st.mu);
        return false;
    }

    crtblas_timing_t timing{};
    const crtblas_status_t rc = call(st.ctx, &timing);
    if (rc == CRTBLAS_OK) {
        st.refusals.accepted();
        st.offloaded_calls.fetch_add(1, std::memory_order_relaxed);
        st.offloaded_gflops += 2.0 * macs * 1e-9;
        if (st.verbose) {
            std::fprintf(stderr,
                         "[flexiblas-crtblas] %s(%lldx%lldx%lld) GPU=%.3fms wall=%.3fms (split=%.2f gemm=%.2f crt=%.2f)\n",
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
                     "[flexiblas-crtblas] Chain fallback to FlexiBLAS backend (%s, rc=%d, flags=0x%x, spread=%u)\n",
                     name, static_cast<int>(rc), timing.flags, timing.max_spread);
    }
    st.refusals.refused(rc, timing.flags, st.accuracy, "flexiblas-crtblas");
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

template <typename Fn>
static Fn resolve_chain(std::atomic<void *> &cache, const char *sym1, const char *sym2) {
    void *p = cache.load(std::memory_order_acquire);
    if (!p) {
        p = dlsym(RTLD_DEFAULT, sym1);
        if (!p && sym2) p = dlsym(RTLD_DEFAULT, sym2);
        if (p) {
            cache.store(p, std::memory_order_release);
        } else {
            std::fprintf(stderr, "[flexiblas-crtblas] FATAL: unable to resolve '%s'\n", sym1);
            std::abort();
        }
    }
    return reinterpret_cast<Fn>(p);
}

} // namespace

extern "C" {

void __flexiblas_hook_initialize(void) {
    register_atfork_once();
    auto &st = state();
    pthread_mutex_lock(&st.mu);
    st.ensure_init_locked();
    pthread_mutex_unlock(&st.mu);
}

void __flexiblas_hook_finalize(void) {
    auto &st = state();
    pthread_mutex_lock(&st.mu);
    if (st.verbose && !st.forked_child) {
        std::fprintf(stderr,
                     "[flexiblas-crtblas] Summary: offloaded=%llu (%.2f GFLOPs), cpu_small=%llu, fallback=%llu\n",
                     static_cast<unsigned long long>(st.offloaded_calls.load()),
                     st.offloaded_gflops,
                     static_cast<unsigned long long>(st.cpu_small_calls.load()),
                     static_cast<unsigned long long>(st.fallback_calls.load()));
    }
    if (st.ctx && !st.forked_child) {
        crtblas_destroy(st.ctx);
        st.ctx = nullptr;
    }
    pthread_mutex_unlock(&st.mu);
}

void hook_dgemm(char *transa, char *transb,
                fb_int *m, fb_int *n, fb_int *k,
                double *alpha, double *a, fb_int *lda,
                double *b, fb_int *ldb,
                double *beta, double *c, fb_int *ldc,
                size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                        *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static std::atomic<void *> cache{nullptr};
    auto chain_fn = resolve_chain<chain_dgemm_fn>(cache, "flexiblas_chain_dgemm_", "flexiblas_chain_dgemm");
    ChainGuard guard;
    chain_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

void hook_dsyrk(char *uplo, char *trans, fb_int *n, fb_int *k,
                double *alpha, double *a, fb_int *lda,
                double *beta, double *c, fb_int *ldc,
                size_t len_u, size_t len_t) {
    crtblas_uplo_t ul{};
    crtblas_trans_t tr{};
    if (uplo && trans && parse_uplo_char(*uplo, &ul) && parse_trans_char(*trans, &tr)) {
        if (try_offload_dsyrk(CRTBLAS_COL_MAJOR, ul, tr, *n, *k, *alpha, a, *lda, *beta, c, *ldc)) return;
    }
    static std::atomic<void *> cache{nullptr};
    auto chain_fn = resolve_chain<chain_dsyrk_fn>(cache, "flexiblas_chain_dsyrk_", "flexiblas_chain_dsyrk");
    ChainGuard guard;
    chain_fn(uplo, trans, n, k, alpha, a, lda, beta, c, ldc, len_u, len_t);
}

void hook_zgemm(char *transa, char *transb,
                fb_int *m, fb_int *n, fb_int *k,
                crtblas_c128_t *alpha, crtblas_c128_t *a, fb_int *lda,
                crtblas_c128_t *b, fb_int *ldb,
                crtblas_c128_t *beta, crtblas_c128_t *c, fb_int *ldc,
                size_t len_a, size_t len_b) {
    crtblas_trans_t ta{}, tb{};
    if (transa && transb && alpha && beta && parse_trans_char(*transa, &ta) && parse_trans_char(*transb, &tb)) {
        if (try_offload_zgemm(CRTBLAS_COL_MAJOR, ta, tb, *m, *n, *k,
                              *alpha, a, *lda, b, *ldb, *beta, c, *ldc)) {
            return;
        }
    }
    static std::atomic<void *> cache{nullptr};
    auto chain_fn = resolve_chain<chain_dgemm_fn>(cache, "flexiblas_chain_zgemm_", "flexiblas_chain_zgemm");
    ChainGuard guard;
    chain_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_a, len_b);
}

} // extern "C"
