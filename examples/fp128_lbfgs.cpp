// FP128 vs FP64 vs FP32 Full-Batch L-BFGS on Modular-Arithmetic Grokking Transformer.
//
// Tests a smooth (C^infty SiLU) 1-layer Transformer on (a + b) mod 97 with exact L2
// regularized cross-entropy objective:
//     F(W) = CE(W) + (lambda / 2) * ||W_decay||_2^2
// using cancellation-free cross-entropy (log1p on non-target exponentials) so any
// numerical stall is purely from second-order curvature / line-search precision,
// not trivial softmax underflow.
//
// Compares L-BFGS (Strong Wolfe line search, history m=50) across:
//   1. FP128 (GPU crtblas_qgemm_dev + __float128 L-BFGS)
//   2. FP64  (GPU crtblas_dgemm_dev + double L-BFGS)
//   3. FP32  (CPU float L-BFGS)
//
// Usage:
//   ./build/fp128_lbfgs --device 4070 --gradcheck
//   ./build/fp128_lbfgs --device 4070 --steps 400 --wd 1e-3 --hist 50 --csv build/lbfgs_results.csv

#include "crtblas.h"

#include <quadmath.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using f128 = __float128;

inline float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float  m_exp(float x)   { return std::exp(x); }
inline double m_exp(double x)  { return std::exp(x); }
inline f128   m_exp(f128 x)    { return expq(x); }

inline float  m_log(float x)   { return std::log(x); }
inline double m_log(double x)  { return std::log(x); }
inline f128   m_log(f128 x)    { return logq(x); }

inline float  m_log1p(float x)  { return std::log1p(x); }
inline double m_log1p(double x) { return std::log1p(x); }
inline f128   m_log1p(f128 x)   { return log1pq(x); }

inline float  m_sqrt(float x)  { return std::sqrt(x); }
inline double m_sqrt(double x) { return std::sqrt(x); }
inline f128   m_sqrt(f128 x)   { return sqrtq(x); }

inline float  m_abs(float x)   { return std::fabs(x); }
inline double m_abs(double x)  { return std::fabs(x); }
inline f128   m_abs(f128 x)    { return fabsq(x); }

inline bool m_isfinite(float x)  { return std::isfinite(x); }
inline bool m_isfinite(double x) { return std::isfinite(x); }
inline bool m_isfinite(f128 x)   { return finiteq(x) != 0; }

inline double to_f64(float x)  { return static_cast<double>(x); }
inline double to_f64(double x) { return x; }
inline double to_f64(f128 x)   { return static_cast<double>(x); }

// Numerically stable sigmoid(x) = 1 / (1 + exp(-x))
template <typename T>
inline T m_sigmoid(T x) {
    if (x >= T(0)) {
        T e = m_exp(-x);
        return T(1) / (T(1) + e);
    } else {
        T e = m_exp(x);
        return e / (T(1) + e);
    }
}

struct Config {
    int P = 97;
    int V = 98;
    int T = 3;
    int D = 128;
    int H = 4;
    int D_MLP = 512;
    double train_frac = 0.40;
    int steps = 400;
    int log_every = 20;
    int hist = 50;            // L-BFGS history size m
    uint64_t seed = 42;
    double wd = 1.0 / 1024.0; // exact dyadic L2 coefficient lambda = 2^-10
    double c1 = 1.0 / 16384.0; // Armijo constant (dyadic ~6.1e-5)
    double c2 = 7.0 / 8.0;     // Strong Wolfe curvature constant (dyadic 0.875)
    bool only_f64 = false;
    bool skip_f128 = false;
    bool skip_f32 = false;
};

struct Dataset {
    std::vector<int> tr_tok;
    std::vector<int> tr_y;
    std::vector<int> va_tok;
    std::vector<int> va_y;
    int B_tr = 0;
    int B_va = 0;
};

Dataset make_dataset(const Config &cfg) {
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<size_t>(cfg.P) * cfg.P);
    for (int a = 0; a < cfg.P; ++a)
        for (int b = 0; b < cfg.P; ++b)
            pairs.emplace_back(a, b);
    std::mt19937_64 rng(cfg.seed);
    std::shuffle(pairs.begin(), pairs.end(), rng);

    Dataset ds;
    ds.B_tr = static_cast<int>(pairs.size() * cfg.train_frac);
    ds.B_va = static_cast<int>(pairs.size()) - ds.B_tr;

    ds.tr_tok.resize(static_cast<size_t>(ds.B_tr) * 3);
    ds.tr_y.resize(static_cast<size_t>(ds.B_tr));
    for (int i = 0; i < ds.B_tr; ++i) {
        auto [a, b] = pairs[i];
        ds.tr_tok[i * 3 + 0] = a;
        ds.tr_tok[i * 3 + 1] = b;
        ds.tr_tok[i * 3 + 2] = cfg.P;
        ds.tr_y[i] = (a + b) % cfg.P;
    }

    ds.va_tok.resize(static_cast<size_t>(ds.B_va) * 3);
    ds.va_y.resize(static_cast<size_t>(ds.B_va));
    for (int i = 0; i < ds.B_va; ++i) {
        auto [a, b] = pairs[ds.B_tr + i];
        ds.va_tok[i * 3 + 0] = a;
        ds.va_tok[i * 3 + 1] = b;
        ds.va_tok[i * 3 + 2] = cfg.P;
        ds.va_y[i] = (a + b) % cfg.P;
    }
    return ds;
}

void cpu_sgemm(bool ta, bool tb, int M, int N, int K,
               const float *A, int lda, const float *B, int ldb,
               float *C, int ldc) {
    std::vector<float> Bt(static_cast<size_t>(N) * K);
    if (!tb) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                Bt[static_cast<size_t>(n) * K + k] = B[static_cast<size_t>(k) * ldb + n];
    } else {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n)
            std::memcpy(Bt.data() + static_cast<size_t>(n) * K,
                        B + static_cast<size_t>(n) * ldb,
                        static_cast<size_t>(K) * sizeof(float));
    }
    std::vector<float> At;
    if (ta) {
        At.resize(static_cast<size_t>(M) * K);
#pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                At[static_cast<size_t>(m) * K + k] = A[static_cast<size_t>(k) * lda + m];
    }
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *arow = ta ? (At.data() + static_cast<size_t>(m) * K)
                               : (A + static_cast<size_t>(m) * lda);
        float *crow = C + static_cast<size_t>(m) * ldc;
        for (int n = 0; n < N; ++n) {
            const float *brow = Bt.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += arow[k] * brow[k];
            crow[n] = acc;
        }
    }
}

struct GpuBuf {
    crtblas_ctx_t *ctx = nullptr;
    crtblas_buf_t *buf = nullptr;
    size_t cap = 0;
    void ensure(crtblas_ctx_t *c, size_t bytes) {
        if (buf && cap >= bytes) return;
        free();
        ctx = c;
        buf = crtblas_buf_alloc(c, bytes);
        if (!buf) {
            std::fprintf(stderr, "FATAL: crtblas_buf_alloc(%zu) failed\n", bytes);
            std::exit(1);
        }
        cap = bytes;
    }
    void free() {
        if (buf && ctx) crtblas_buf_free(ctx, buf);
        buf = nullptr;
        cap = 0;
    }
    ~GpuBuf() { free(); }
};

struct GpuScratch {
    crtblas_ctx_t *ctx = nullptr;
    GpuBuf X0, X0_p2, Q2, K, V, Ctx, O2, X1, Pre, H, X2, Logits;
    GpuBuf dLogits, dX2, dH, dPre, dX1, dCtx, dQ2, dK, dV, dTmp;
    GpuBuf W_Q, W_K, W_V, W_O, W_1, W_2, W_U, dW;

    template <typename T>
    void upload(GpuBuf &g, const std::vector<T> &v) {
        size_t bytes = v.size() * sizeof(T);
        g.ensure(ctx, bytes);
        if (crtblas_buf_upload(ctx, g.buf, 0, v.data(), bytes) != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_buf_upload failed\n");
            std::exit(1);
        }
    }
    template <typename T>
    void download(const GpuBuf &g, std::vector<T> &v) {
        size_t bytes = v.size() * sizeof(T);
        if (crtblas_buf_download(ctx, g.buf, 0, v.data(), bytes) != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_buf_download failed\n");
            std::exit(1);
        }
    }
    void gemm_f64(bool ta, bool tb, int M, int N, int K,
                  const GpuBuf &A, int lda, const GpuBuf &B, int ldb, GpuBuf &C, int ldc) {
        C.ensure(ctx, static_cast<size_t>(M) * N * sizeof(double));
        crtblas_status_t rc = crtblas_dgemm_dev(
            ctx, CRTBLAS_ROW_MAJOR, ta ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            tb ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            M, N, K, 1.0, A.buf, lda, B.buf, ldb, 0.0, C.buf, ldc, nullptr);
        if (rc != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_dgemm_dev failed (%d)\n", (int)rc);
            std::exit(1);
        }
    }
    void gemm_f128(bool ta, bool tb, int M, int N, int K,
                   const GpuBuf &A, int lda, const GpuBuf &B, int ldb, GpuBuf &C, int ldc) {
        C.ensure(ctx, static_cast<size_t>(M) * N * sizeof(crtblas_f128_t));
        crtblas_f128_t one{0ull, 0x3FFF000000000000ull}, zero{0ull, 0ull};
        crtblas_status_t rc = crtblas_qgemm_dev(
            ctx, CRTBLAS_ROW_MAJOR, ta ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            tb ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            M, N, K, one, A.buf, lda, B.buf, ldb, zero, C.buf, ldc, nullptr);
        if (rc != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_qgemm_dev failed (%d)\n", (int)rc);
            std::exit(1);
        }
    }
};

struct ParamTensor {
    std::string name;
    bool decay = true;
    size_t offset = 0;
    size_t count = 0;
};

struct StepRecord {
    int step = 0;
    int fevals = 0;
    double obj = 0.0;
    double tr_ce = 0.0;
    double tr_acc = 0.0;
    double va_ce = 0.0;
    double va_acc = 0.0;
    double grad_norm = 0.0;
    double w_norm = 0.0;
    double alpha = 0.0;
    int ls_fails = 0;
    int sy_skips = 0;
    int dir_resets = 0;
    double elapsed_s = 0.0;
};

template <typename T>
inline T vec_dot(const std::vector<T> &a, const std::vector<T> &b) {
    T acc = T(0);
    for (size_t i = 0; i < a.size(); ++i) acc += a[i] * b[i];
    return acc;
}

template <typename T>
inline T vec_norm(const std::vector<T> &a) {
    return m_sqrt(vec_dot(a, a));
}

template <typename T>
struct SmoothGrokModel {
    Config cfg;
    GpuScratch *gpu = nullptr;

    std::vector<T> params, grads;
    std::vector<ParamTensor> meta;
    size_t oWE, oWpos, oWQ, oWK, oWV, oWO, oW1, ob1, oW2, ob2, oWU;

    std::vector<T> X0, X0_p2, Q2, K, V, Att, Ctx, O2, X1, Pre, Sig, H, M_out, X2, Logits;
    std::vector<T> dLogits, dX2, dH, dPre, dX1, dX1_mlp, dCtx, dQ2, dK, dV, dX0_q2, dX0_k, dX0_v;
    std::vector<T> dW_tmp;

    explicit SmoothGrokModel(const Config &c, GpuScratch *g = nullptr)
        : cfg(c), gpu(g) {
        auto add = [&](const char *nm, size_t cnt, bool dec) -> size_t {
            size_t off = params.size();
            meta.push_back({nm, dec, off, cnt});
            params.resize(off + cnt, T(0));
            return off;
        };
        oWE   = add("W_E",   static_cast<size_t>(cfg.V) * cfg.D,     true);
        oWpos = add("W_pos", static_cast<size_t>(cfg.T) * cfg.D,     true);
        oWQ   = add("W_Q",   static_cast<size_t>(cfg.D) * cfg.D,     true);
        oWK   = add("W_K",   static_cast<size_t>(cfg.D) * cfg.D,     true);
        oWV   = add("W_V",   static_cast<size_t>(cfg.D) * cfg.D,     true);
        oWO   = add("W_O",   static_cast<size_t>(cfg.D) * cfg.D,     true);
        oW1   = add("W_1",   static_cast<size_t>(cfg.D) * cfg.D_MLP, true);
        ob1   = add("b_1",   static_cast<size_t>(cfg.D_MLP),         false);
        oW2   = add("W_2",   static_cast<size_t>(cfg.D_MLP) * cfg.D, true);
        ob2   = add("b_2",   static_cast<size_t>(cfg.D),             false);
        oWU   = add("W_U",   static_cast<size_t>(cfg.D) * cfg.P,     true);
        grads.assign(params.size(), T(0));
    }

    void init_from_bf16_vec(const std::vector<float> &init_w) {
        for (size_t i = 0; i < params.size(); ++i) params[i] = static_cast<T>(init_w[i]);
    }

    void host_gemm(bool ta, bool tb, int M, int N, int K,
                   const T *A, int lda, const T *B, int ldb, T *C, int ldc) {
        if constexpr (std::is_same_v<T, float>) {
            cpu_sgemm(ta, tb, M, N, K, A, lda, B, ldb, C, ldc);
        }
    }

    void upload_weights_gpu() {
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, f128>) {
            auto up = [&](GpuBuf &gb, size_t off, size_t cnt) {
                size_t bytes = cnt * sizeof(T);
                gb.ensure(gpu->ctx, bytes);
                if (crtblas_buf_upload(gpu->ctx, gb.buf, 0, params.data() + off, bytes) != CRTBLAS_OK) {
                    std::fprintf(stderr, "FATAL: weight upload failed\n");
                    std::exit(1);
                }
            };
            up(gpu->W_Q, oWQ, static_cast<size_t>(cfg.D) * cfg.D);
            up(gpu->W_K, oWK, static_cast<size_t>(cfg.D) * cfg.D);
            up(gpu->W_V, oWV, static_cast<size_t>(cfg.D) * cfg.D);
            up(gpu->W_O, oWO, static_cast<size_t>(cfg.D) * cfg.D);
            up(gpu->W_1, oW1, static_cast<size_t>(cfg.D) * cfg.D_MLP);
            up(gpu->W_2, oW2, static_cast<size_t>(cfg.D_MLP) * cfg.D);
            up(gpu->W_U, oWU, static_cast<size_t>(cfg.D) * cfg.P);
        }
    }

    void dev_gemm(bool ta, bool tb, int M, int N, int K,
                  const GpuBuf &A, int lda, const GpuBuf &B, int ldb, GpuBuf &C, int ldc) {
        if constexpr (std::is_same_v<T, double>) {
            gpu->gemm_f64(ta, tb, M, N, K, A, lda, B, ldb, C, ldc);
        } else if constexpr (std::is_same_v<T, f128>) {
            gpu->gemm_f128(ta, tb, M, N, K, A, lda, B, ldb, C, ldc);
        }
    }

    // Returns (ce_loss, accuracy)
    std::pair<T, double> forward_ce(const int *tok, const int *y, int B, bool need_grad) {
        const int D = cfg.D, Hn = cfg.H, DH = D / Hn, M = cfg.D_MLP, P = cfg.P;
        const size_t BD = static_cast<size_t>(B) * D;
        const size_t B3D = static_cast<size_t>(B) * 3 * D;
        const size_t BM = static_cast<size_t>(B) * M;
        const size_t BP = static_cast<size_t>(B) * P;

        X0.resize(B3D); X0_p2.resize(BD); Q2.resize(BD); K.resize(B3D); V.resize(B3D);
        Att.resize(static_cast<size_t>(B) * Hn * 3);
        Ctx.resize(BD); O2.resize(BD); X1.resize(BD);
        Pre.resize(BM); Sig.resize(BM); H.resize(BM); M_out.resize(BD); X2.resize(BD);
        Logits.resize(BP);

        const T *WE = params.data() + oWE;
        const T *Wp = params.data() + oWpos;
#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < 3; ++p) {
                int tid = tok[b * 3 + p];
                const T *erow = WE + static_cast<size_t>(tid) * D;
                const T *prow = Wp + static_cast<size_t>(p) * D;
                T *dst = X0.data() + static_cast<size_t>(b * 3 + p) * D;
                for (int j = 0; j < D; ++j) dst[j] = erow[j] + prow[j];
            }
            std::memcpy(X0_p2.data() + static_cast<size_t>(b) * D,
                        X0.data() + static_cast<size_t>(b * 3 + 2) * D,
                        static_cast<size_t>(D) * sizeof(T));
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, D, X0_p2.data(), D, params.data() + oWQ, D, Q2.data(), D);
            host_gemm(false, false, 3 * B, D, D, X0.data(), D, params.data() + oWK, D, K.data(), D);
            host_gemm(false, false, 3 * B, D, D, X0.data(), D, params.data() + oWV, D, V.data(), D);
        } else {
            upload_weights_gpu();
            gpu->upload(gpu->X0, X0);
            gpu->upload(gpu->X0_p2, X0_p2);
            dev_gemm(false, false, B, D, D, gpu->X0_p2, D, gpu->W_Q, D, gpu->Q2, D);
            dev_gemm(false, false, 3 * B, D, D, gpu->X0, D, gpu->W_K, D, gpu->K, D);
            dev_gemm(false, false, 3 * B, D, D, gpu->X0, D, gpu->W_V, D, gpu->V, D);
            gpu->download(gpu->Q2, Q2);
            gpu->download(gpu->K, K);
            gpu->download(gpu->V, V);
        }

        const T inv_sqrt_dh = T(1) / m_sqrt(static_cast<T>(DH));
#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < Hn; ++h) {
                const T *qrow = Q2.data() + static_cast<size_t>(b) * D + h * DH;
                T s[3];
                for (int p = 0; p < 3; ++p) {
                    const T *krow = K.data() + static_cast<size_t>(b * 3 + p) * D + h * DH;
                    T dot = T(0);
                    for (int k = 0; k < DH; ++k) dot += qrow[k] * krow[k];
                    s[p] = dot * inv_sqrt_dh;
                }
                T smax = s[0];
                if (s[1] > smax) smax = s[1];
                if (s[2] > smax) smax = s[2];
                T e0 = m_exp(s[0] - smax), e1 = m_exp(s[1] - smax), e2 = m_exp(s[2] - smax);
                T esum = e0 + e1 + e2;
                T a0 = e0 / esum, a1 = e1 / esum, a2 = e2 / esum;
                T *arow = Att.data() + static_cast<size_t>(b * Hn + h) * 3;
                arow[0] = a0; arow[1] = a1; arow[2] = a2;

                const T *v0 = V.data() + static_cast<size_t>(b * 3 + 0) * D + h * DH;
                const T *v1 = V.data() + static_cast<size_t>(b * 3 + 1) * D + h * DH;
                const T *v2 = V.data() + static_cast<size_t>(b * 3 + 2) * D + h * DH;
                T *crow = Ctx.data() + static_cast<size_t>(b) * D + h * DH;
                for (int k = 0; k < DH; ++k) crow[k] = a0 * v0[k] + a1 * v1[k] + a2 * v2[k];
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, D, Ctx.data(), D, params.data() + oWO, D, O2.data(), D);
            for (size_t i = 0; i < BD; ++i) X1[i] = X0_p2[i] + O2[i];
            host_gemm(false, false, B, M, D, X1.data(), D, params.data() + oW1, M, Pre.data(), M);
        } else {
            gpu->upload(gpu->Ctx, Ctx);
            dev_gemm(false, false, B, D, D, gpu->Ctx, D, gpu->W_O, D, gpu->O2, D);
            gpu->download(gpu->O2, O2);
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < BD; ++i) X1[i] = X0_p2[i] + O2[i];
            gpu->upload(gpu->X1, X1);
            dev_gemm(false, false, B, M, D, gpu->X1, D, gpu->W_1, M, gpu->Pre, M);
            gpu->download(gpu->Pre, Pre);
        }

        // Smooth SiLU activation: h = v * sigmoid(v)
        const T *b1 = params.data() + ob1;
#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            T *prow = Pre.data() + static_cast<size_t>(b) * M;
            T *srow = Sig.data() + static_cast<size_t>(b) * M;
            T *hrow = H.data() + static_cast<size_t>(b) * M;
            for (int j = 0; j < M; ++j) {
                T v = prow[j] + b1[j];
                T sg = m_sigmoid(v);
                prow[j] = v;
                srow[j] = sg;
                hrow[j] = v * sg;
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, M, H.data(), M, params.data() + oW2, D, M_out.data(), D);
            const T *b2 = params.data() + ob2;
#pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b)
                for (int j = 0; j < D; ++j) {
                    size_t idx = static_cast<size_t>(b) * D + j;
                    X2[idx] = X1[idx] + M_out[idx] + b2[j];
                }
            host_gemm(false, false, B, P, D, X2.data(), D, params.data() + oWU, P, Logits.data(), P);
        } else {
            gpu->upload(gpu->H, H);
            dev_gemm(false, false, B, D, M, gpu->H, M, gpu->W_2, D, gpu->O2, D);
            gpu->download(gpu->O2, M_out);
            const T *b2 = params.data() + ob2;
#pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b)
                for (int j = 0; j < D; ++j) {
                    size_t idx = static_cast<size_t>(b) * D + j;
                    X2[idx] = X1[idx] + M_out[idx] + b2[j];
                }
            gpu->upload(gpu->X2, X2);
            dev_gemm(false, false, B, P, D, gpu->X2, D, gpu->W_U, P, gpu->Logits, P);
            gpu->download(gpu->Logits, Logits);
        }

        // Cancellation-free cross-entropy loss + dLogits (preserves full mantissa even at loss 1e-35!)
        if (need_grad) dLogits.resize(BP);
        std::vector<T> sample_losses(static_cast<size_t>(B));
        std::vector<int> correct(static_cast<size_t>(B), 0);
        const T invB = T(1) / static_cast<T>(B);

#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            const T *lrow = Logits.data() + static_cast<size_t>(b) * P;
            int target = y[b];
            T lmax = lrow[0];
            int best = 0;
            for (int c = 1; c < P; ++c) {
                if (lrow[c] > lmax) { lmax = lrow[c]; best = c; }
            }
            if (best == target) {
                correct[b] = 1;
                // All z_c - z_y <= 0 -> sum non-target exponentials directly (zero cancellation!)
                T s_neq = T(0);
                for (int c = 0; c < P; ++c) {
                    if (c != target) s_neq += m_exp(lrow[c] - lrow[target]);
                }
                sample_losses[b] = m_log1p(s_neq);
                if (need_grad) {
                    T *dl = dLogits.data() + static_cast<size_t>(b) * P;
                    T inv_den = invB / (T(1) + s_neq);
                    for (int c = 0; c < P; ++c) {
                        if (c == target) dl[c] = -s_neq * inv_den;
                        else             dl[c] = m_exp(lrow[c] - lrow[target]) * inv_den;
                    }
                }
            } else {
                T zsum = T(0);
                for (int c = 0; c < P; ++c) zsum += m_exp(lrow[c] - lmax);
                sample_losses[b] = -(lrow[target] - lmax) + m_log(zsum);
                if (need_grad) {
                    T *dl = dLogits.data() + static_cast<size_t>(b) * P;
                    for (int c = 0; c < P; ++c) {
                        T prob = m_exp(lrow[c] - lmax) / zsum;
                        dl[c] = (prob - (c == target ? T(1) : T(0))) * invB;
                    }
                }
            }
        }

        T total_loss = T(0);
        int total_corr = 0;
        for (int b = 0; b < B; ++b) {
            total_loss += sample_losses[b];
            total_corr += correct[b];
        }
        return {total_loss * invB, static_cast<double>(total_corr) / B};
    }

    void backward_ce(const int *tok, int B) {
        const int D = cfg.D, Hn = cfg.H, DH = D / Hn, M = cfg.D_MLP, P = cfg.P;
        const size_t BD = static_cast<size_t>(B) * D;
        const size_t B3D = static_cast<size_t>(B) * 3 * D;
        const size_t BM = static_cast<size_t>(B) * M;

        std::fill(grads.begin(), grads.end(), T(0));
        dX2.resize(BD); dH.resize(BM); dPre.resize(BM); dX1.resize(BD); dX1_mlp.resize(BD);
        dCtx.resize(BD); dQ2.resize(BD); dK.resize(B3D); dV.resize(B3D);
        dX0_q2.resize(BD); dX0_k.resize(B3D); dX0_v.resize(B3D);

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, P, dLogits.data(), P, params.data() + oWU, P, dX2.data(), D);
            host_gemm(true, false, D, P, B, X2.data(), D, dLogits.data(), P, grads.data() + oWU, P);
        } else {
            gpu->upload(gpu->dLogits, dLogits);
            dev_gemm(false, true, B, D, P, gpu->dLogits, P, gpu->W_U, P, gpu->dX2, D);
            dev_gemm(true, false, D, P, B, gpu->X2, D, gpu->dLogits, P, gpu->dW, P);
            dW_tmp.resize(static_cast<size_t>(D) * P);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWU, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dX2, dX2);
        }

        T *gb2 = grads.data() + ob2;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < D; ++j) {
            T acc = T(0);
            for (int b = 0; b < B; ++b) acc += dX2[static_cast<size_t>(b) * D + j];
            gb2[j] = acc;
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, M, D, dX2.data(), D, params.data() + oW2, D, dH.data(), M);
            host_gemm(true, false, M, D, B, H.data(), M, dX2.data(), D, grads.data() + oW2, D);
        } else {
            dev_gemm(false, true, B, M, D, gpu->dX2, D, gpu->W_2, D, gpu->dH, M);
            dev_gemm(true, false, M, D, B, gpu->H, M, gpu->dX2, D, gpu->dW, D);
            dW_tmp.resize(static_cast<size_t>(M) * D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oW2, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dH, dH);
        }

        // SiLU backward: d(x*sig(x))/dx = sig(x) * (1 + x * (1 - sig(x)))
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < BM; ++i) {
            T sg = Sig[i];
            T dsilu = sg * (T(1) + Pre[i] * (T(1) - sg));
            dPre[i] = dH[i] * dsilu;
        }
        T *gb1 = grads.data() + ob1;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < M; ++j) {
            T acc = T(0);
            for (int b = 0; b < B; ++b) acc += dPre[static_cast<size_t>(b) * M + j];
            gb1[j] = acc;
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, M, dPre.data(), M, params.data() + oW1, M, dX1_mlp.data(), D);
            host_gemm(true, false, D, M, B, X1.data(), D, dPre.data(), M, grads.data() + oW1, M);
        } else {
            gpu->upload(gpu->dPre, dPre);
            dev_gemm(false, true, B, D, M, gpu->dPre, M, gpu->W_1, M, gpu->dTmp, D);
            dev_gemm(true, false, D, M, B, gpu->X1, D, gpu->dPre, M, gpu->dW, M);
            dW_tmp.resize(static_cast<size_t>(D) * M);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oW1, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dTmp, dX1_mlp);
        }
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < BD; ++i) dX1[i] = dX2[i] + dX1_mlp[i];

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, D, dX1.data(), D, params.data() + oWO, D, dCtx.data(), D);
            host_gemm(true, false, D, D, B, Ctx.data(), D, dX1.data(), D, grads.data() + oWO, D);
        } else {
            gpu->upload(gpu->dX1, dX1);
            dev_gemm(false, true, B, D, D, gpu->dX1, D, gpu->W_O, D, gpu->dCtx, D);
            dev_gemm(true, false, D, D, B, gpu->Ctx, D, gpu->dX1, D, gpu->dW, D);
            dW_tmp.resize(static_cast<size_t>(D) * D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWO, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dCtx, dCtx);
        }

        const T inv_sqrt_dh = T(1) / m_sqrt(static_cast<T>(DH));
#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < Hn; ++h) {
                const T *dc = dCtx.data() + static_cast<size_t>(b) * D + h * DH;
                const T *ar = Att.data() + static_cast<size_t>(b * Hn + h) * 3;
                const T *qr = Q2.data() + static_cast<size_t>(b) * D + h * DH;
                T datt[3];
                for (int p = 0; p < 3; ++p) {
                    const T *vr = V.data() + static_cast<size_t>(b * 3 + p) * D + h * DH;
                    T *dvr = dV.data() + static_cast<size_t>(b * 3 + p) * D + h * DH;
                    T dot = T(0);
                    for (int k = 0; k < DH; ++k) {
                        dot += dc[k] * vr[k];
                        dvr[k] = ar[p] * dc[k];
                    }
                    datt[p] = dot;
                }
                T da_dot = ar[0] * datt[0] + ar[1] * datt[1] + ar[2] * datt[2];
                T ds[3];
                for (int p = 0; p < 3; ++p) ds[p] = ar[p] * (datt[p] - da_dot) * inv_sqrt_dh;

                T *dqr = dQ2.data() + static_cast<size_t>(b) * D + h * DH;
                for (int k = 0; k < DH; ++k) {
                    T k0 = K[static_cast<size_t>(b * 3 + 0) * D + h * DH + k];
                    T k1 = K[static_cast<size_t>(b * 3 + 1) * D + h * DH + k];
                    T k2 = K[static_cast<size_t>(b * 3 + 2) * D + h * DH + k];
                    dqr[k] = ds[0] * k0 + ds[1] * k1 + ds[2] * k2;
                }
                for (int p = 0; p < 3; ++p) {
                    T *dkr = dK.data() + static_cast<size_t>(b * 3 + p) * D + h * DH;
                    for (int k = 0; k < DH; ++k) dkr[k] = ds[p] * qr[k];
                }
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, D, dQ2.data(), D, params.data() + oWQ, D, dX0_q2.data(), D);
            host_gemm(true, false, D, D, B, X0_p2.data(), D, dQ2.data(), D, grads.data() + oWQ, D);
            host_gemm(false, true, 3 * B, D, D, dK.data(), D, params.data() + oWK, D, dX0_k.data(), D);
            host_gemm(true, false, D, D, 3 * B, X0.data(), D, dK.data(), D, grads.data() + oWK, D);
            host_gemm(false, true, 3 * B, D, D, dV.data(), D, params.data() + oWV, D, dX0_v.data(), D);
            host_gemm(true, false, D, D, 3 * B, X0.data(), D, dV.data(), D, grads.data() + oWV, D);
        } else {
            gpu->upload(gpu->dQ2, dQ2);
            gpu->upload(gpu->dK, dK);
            gpu->upload(gpu->dV, dV);
            dW_tmp.resize(static_cast<size_t>(D) * D);

            dev_gemm(false, true, B, D, D, gpu->dQ2, D, gpu->W_Q, D, gpu->dTmp, D);
            gpu->download(gpu->dTmp, dX0_q2);
            dev_gemm(true, false, D, D, B, gpu->X0_p2, D, gpu->dQ2, D, gpu->dW, D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWQ, dW_tmp.data(), dW_tmp.size() * sizeof(T));

            dev_gemm(false, true, 3 * B, D, D, gpu->dK, D, gpu->W_K, D, gpu->dTmp, D);
            gpu->download(gpu->dTmp, dX0_k);
            dev_gemm(true, false, D, D, 3 * B, gpu->X0, D, gpu->dK, D, gpu->dW, D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWK, dW_tmp.data(), dW_tmp.size() * sizeof(T));

            dev_gemm(false, true, 3 * B, D, D, gpu->dV, D, gpu->W_V, D, gpu->dTmp, D);
            gpu->download(gpu->dTmp, dX0_v);
            dev_gemm(true, false, D, D, 3 * B, gpu->X0, D, gpu->dV, D, gpu->dW, D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWV, dW_tmp.data(), dW_tmp.size() * sizeof(T));
        }

        T *gWE = grads.data() + oWE;
        T *gWp = grads.data() + oWpos;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < D; ++j) {
            for (int b = 0; b < B; ++b) {
                for (int p = 0; p < 3; ++p) {
                    size_t idx3 = static_cast<size_t>(b * 3 + p) * D + j;
                    T dx = dX0_k[idx3] + dX0_v[idx3];
                    if (p == 2) dx += dX1[static_cast<size_t>(b) * D + j] + dX0_q2[static_cast<size_t>(b) * D + j];
                    int tid = tok[b * 3 + p];
                    gWE[static_cast<size_t>(tid) * D + j] += dx;
                    gWp[static_cast<size_t>(p) * D + j] += dx;
                }
            }
        }
    }

    // Evaluates exact regularized objective F(w) = CE(w) + (wd/2) * ||w_decay||^2 and gradient
    struct EvalOut {
        T obj;
        T ce;
        double acc;
        T w_norm;
    };

    EvalOut eval_obj_and_grad(const Dataset &ds, bool need_grad) {
        auto [ce, acc] = forward_ce(ds.tr_tok.data(), ds.tr_y.data(), ds.B_tr, need_grad);
        if (need_grad) backward_ce(ds.tr_tok.data(), ds.B_tr);

        const T lam = static_cast<T>(cfg.wd);
        T w2 = T(0);
        for (const auto &pt : meta) {
            if (!pt.decay) continue;
            for (size_t i = pt.offset; i < pt.offset + pt.count; ++i) {
                w2 += params[i] * params[i];
                if (need_grad) grads[i] += lam * params[i];
            }
        }
        T obj = ce + T(0.5) * lam * w2;
        return {obj, ce, acc, m_sqrt(w2)};
    }

    // Full-batch L-BFGS with Strong Wolfe line search (Nocedal & Wright Alg 3.5/3.6 + 7.4)
    std::vector<StepRecord> train_lbfgs(const Dataset &ds, const char *label) {
        const size_t n = params.size();
        const T c1 = static_cast<T>(cfg.c1);
        const T c2 = static_cast<T>(cfg.c2);

        std::deque<std::vector<T>> S_hist, Y_hist;
        std::deque<T> rho_hist;

        std::vector<StepRecord> hist;
        auto t0 = std::chrono::steady_clock::now();

        int total_fevals = 0;
        int ls_fails = 0, sy_skips = 0, dir_resets = 0;

        auto cur = eval_obj_and_grad(ds, true);
        ++total_fevals;
        std::vector<T> w_cur = params;
        std::vector<T> g_cur = grads;

        auto log_step = [&](int step, double alpha_used) {
            auto [va_ce, va_acc] = forward_ce(ds.va_tok.data(), ds.va_y.data(), ds.B_va, false);
            StepRecord rec;
            rec.step = step;
            rec.fevals = total_fevals;
            rec.obj = to_f64(cur.obj);
            rec.tr_ce = to_f64(cur.ce);
            rec.tr_acc = cur.acc;
            rec.va_ce = to_f64(va_ce);
            rec.va_acc = va_acc;
            rec.grad_norm = to_f64(vec_norm(g_cur));
            rec.w_norm = to_f64(cur.w_norm);
            rec.alpha = alpha_used;
            rec.ls_fails = ls_fails;
            rec.sy_skips = sy_skips;
            rec.dir_resets = dir_resets;
            rec.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            hist.push_back(rec);
            std::printf("[%s] step %3d (fev %4d) | obj=%.10e tr_ce=%.3e | va_ce=%.3e va=%5.1f%% | ||g||=%.3e | a=%.2e fail=%d skip=%d rst=%d | %.1fs\n",
                        label, rec.step, rec.fevals, rec.obj, rec.tr_ce, rec.va_ce, 100.0 * rec.va_acc,
                        rec.grad_norm, rec.alpha, rec.ls_fails, rec.sy_skips, rec.dir_resets, rec.elapsed_s);
            std::fflush(stdout);
        };

        log_step(0, 0.0);

        std::vector<T> p(n), q(n), w_try(n), g_try(n);
        T last_gamma = T(1);

        for (int step = 1; step <= cfg.steps; ++step) {
            T gnorm = vec_norm(g_cur);
            if (gnorm == T(0)) {
                log_step(step, 0.0);
                break;
            }

            // Two-loop recursion
            if (S_hist.empty()) {
                T scale = (gnorm > T(1)) ? (T(1) / gnorm) : T(1);
                for (size_t i = 0; i < n; ++i) p[i] = -g_cur[i] * scale;
            } else {
                q = g_cur;
                int m = static_cast<int>(S_hist.size());
                std::vector<T> alpha_loop(m);
                for (int i = m - 1; i >= 0; --i) {
                    alpha_loop[i] = rho_hist[i] * vec_dot(S_hist[i], q);
                    for (size_t j = 0; j < n; ++j) q[j] -= alpha_loop[i] * Y_hist[i][j];
                }
                for (size_t j = 0; j < n; ++j) p[j] = last_gamma * q[j];
                for (int i = 0; i < m; ++i) {
                    T beta = rho_hist[i] * vec_dot(Y_hist[i], p);
                    T diff = alpha_loop[i] - beta;
                    for (size_t j = 0; j < n; ++j) p[j] += S_hist[i][j] * diff;
                }
                for (size_t j = 0; j < n; ++j) p[j] = -p[j];
            }

            T dg0 = vec_dot(g_cur, p);
            if (!(dg0 < T(0)) || !m_isfinite(dg0)) {
                ++dir_resets;
                S_hist.clear(); Y_hist.clear(); rho_hist.clear();
                T scale = (gnorm > T(1)) ? (T(1) / gnorm) : T(1);
                for (size_t i = 0; i < n; ++i) p[i] = -g_cur[i] * scale;
                dg0 = vec_dot(g_cur, p);
            }

            // Evaluate along ray w_cur + a * p
            auto eval_ray = [&](T a, EvalOut &eo, std::vector<T> &gout) -> T {
                for (size_t i = 0; i < n; ++i) params[i] = w_cur[i] + a * p[i];
                eo = eval_obj_and_grad(ds, true);
                ++total_fevals;
                gout = grads;
                return vec_dot(gout, p);
            };

            // Strong Wolfe line search (Nocedal & Wright Alg 3.5 + 3.6)
            const T f0 = cur.obj;
            T a_prev = T(0), f_prev = f0, dg_prev = dg0;
            T a_cur = T(1);
            EvalOut best_eo = cur;
            std::vector<T> best_g = g_cur;
            T best_a = T(0);
            bool accepted = false;

            auto zoom = [&](T alo, T flo, T dglo, T ahi, T fhi) {
                for (int z = 0; z < 10; ++z) {
                    T aj = T(0.5) * (alo + ahi);
                    if (aj == alo || aj == ahi) break;
                    EvalOut eo;
                    T dgj = eval_ray(aj, eo, g_try);
                    if (!m_isfinite(eo.obj) || eo.obj > f0 + c1 * aj * dg0 || eo.obj >= flo) {
                        ahi = aj; fhi = eo.obj;
                    } else {
                        if (m_abs(dgj) <= -c2 * dg0) {
                            best_a = aj; best_eo = eo; best_g = g_try; accepted = true;
                            return;
                        }
                        if (dgj * (ahi - alo) >= T(0)) {
                            ahi = alo; fhi = flo;
                        }
                        alo = aj; flo = eo.obj; dglo = dgj;
                        // Keep best strictly decreasing point even if curvature isn't met
                        if (eo.obj < best_eo.obj || best_a == T(0)) {
                            best_a = aj; best_eo = eo; best_g = g_try;
                        }
                    }
                }
            };

            for (int it = 0; it < 12; ++it) {
                EvalOut eo;
                T dg = eval_ray(a_cur, eo, g_try);
                if (!m_isfinite(eo.obj) || eo.obj > f0 + c1 * a_cur * dg0 || (it > 0 && eo.obj >= f_prev)) {
                    zoom(a_prev, f_prev, dg_prev, a_cur, eo.obj);
                    break;
                }
                if (m_abs(dg) <= -c2 * dg0) {
                    best_a = a_cur; best_eo = eo; best_g = g_try; accepted = true;
                    break;
                }
                if (dg >= T(0)) {
                    zoom(a_cur, eo.obj, dg, a_prev, f_prev);
                    break;
                }
                a_prev = a_cur; f_prev = eo.obj; dg_prev = dg;
                a_cur = a_cur * T(2);
                if (a_cur > T(64)) {
                    best_a = a_prev; best_eo = eo; best_g = g_try; accepted = true;
                    break;
                }
            }

            if (!accepted && best_a == T(0)) {
                // Backtracking Armijo fallback (down to 2^-20)
                ++ls_fails;
                T a_bt = T(0.5);
                for (int bt = 0; bt < 16; ++bt) {
                    EvalOut eo;
                    eval_ray(a_bt, eo, g_try);
                    if (m_isfinite(eo.obj) && eo.obj < f0) {
                        best_a = a_bt; best_eo = eo; best_g = g_try;
                        break;
                    }
                    a_bt *= T(0.25);
                }
            }

            if (best_a == T(0)) {
                // Completely stalled at precision floor! Reset history once and log.
                params = w_cur;
                grads = g_cur;
                S_hist.clear(); Y_hist.clear(); rho_hist.clear();
                if (step % cfg.log_every == 0 || step == cfg.steps) log_step(step, 0.0);
                continue;
            }

            // Accept step and update L-BFGS history
            std::vector<T> s_vec(n), y_vec(n);
            for (size_t i = 0; i < n; ++i) {
                T w_new = w_cur[i] + best_a * p[i];
                s_vec[i] = w_new - w_cur[i];
                y_vec[i] = best_g[i] - g_cur[i];
                w_cur[i] = w_new;
            }
            params = w_cur;
            g_cur = std::move(best_g);
            grads = g_cur;
            cur = best_eo;

            T sy = vec_dot(s_vec, y_vec);
            T yy = vec_dot(y_vec, y_vec);
            if (sy > T(0) && yy > T(0) && m_isfinite(sy) && m_isfinite(yy)) {
                if (static_cast<int>(S_hist.size()) == cfg.hist) {
                    S_hist.pop_front(); Y_hist.pop_front(); rho_hist.pop_front();
                }
                S_hist.push_back(std::move(s_vec));
                Y_hist.push_back(std::move(y_vec));
                rho_hist.push_back(T(1) / sy);
                last_gamma = sy / yy;
            } else {
                ++sy_skips;
            }

            if (step % cfg.log_every == 0 || step == cfg.steps) {
                log_step(step, to_f64(best_a));
            }
        }
        return hist;
    }
};

std::vector<float> make_bf16_init(const Config &cfg) {
    SmoothGrokModel<float> tmp(cfg);
    std::vector<float> w(tmp.params.size(), 0.0f);
    std::mt19937_64 rng(cfg.seed + 1000);
    for (const auto &pt : tmp.meta) {
        if (!pt.decay) continue;
        double std_dev = 1.0 / std::sqrt(static_cast<double>(cfg.D));
        std::normal_distribution<double> nd(0.0, std_dev);
        for (size_t i = pt.offset; i < pt.offset + pt.count; ++i)
            w[i] = round_bf16(static_cast<float>(nd(rng)));
    }
    return w;
}

int run_gradcheck(crtblas_ctx_t *ctx) {
    Config cfg;
    cfg.P = 11; cfg.V = 12; cfg.D = 32; cfg.H = 4; cfg.D_MLP = 64;
    cfg.train_frac = 0.25; cfg.wd = 1.0 / 64.0;
    Dataset ds = make_dataset(cfg);
    auto init_w = make_bf16_init(cfg);

    GpuScratch gpu; gpu.ctx = ctx;
    SmoothGrokModel<f128> m(cfg, &gpu);
    m.init_from_bf16_vec(init_w);
    m.eval_obj_and_grad(ds, true);
    std::vector<f128> anal = m.grads;

    const f128 h = 1.0e-12Q;
    std::mt19937_64 rng(7);
    double worst_rel = 0.0;
    for (const auto &pt : m.meta) {
        double max_t_rel = 0.0;
        for (int s = 0; s < 3; ++s) {
            size_t idx = pt.offset + (rng() % pt.count);
            f128 orig = m.params[idx];
            m.params[idx] = orig + h;
            f128 fp = m.eval_obj_and_grad(ds, false).obj;
            m.params[idx] = orig - h;
            f128 fm = m.eval_obj_and_grad(ds, false).obj;
            m.params[idx] = orig;

            f128 num = (fp - fm) / (2.0Q * h);
            f128 diff = fabsq(num - anal[idx]);
            f128 denom = fmaxq(fabsq(num) + fabsq(anal[idx]), 1.0e-30Q);
            double rel = static_cast<double>(diff / denom);
            if (rel > max_t_rel) max_t_rel = rel;
            if (rel > worst_rel) worst_rel = rel;
        }
        std::printf("  gradcheck %-6s : max_rel_err = %.3e\n", pt.name.c_str(), max_t_rel);
    }
    if (worst_rel > 1e-16) {
        std::fprintf(stderr, "FAIL: FP128 SiLU+L2 gradcheck worst_rel = %.3e\n", worst_rel);
        return 1;
    }
    std::printf("PASS FP128 SiLU+L2 finite-difference gradcheck (worst_rel = %.3e)!\n", worst_rel);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    const char *dev = nullptr;
    bool do_gradcheck = false;
    Config cfg;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev = argv[++i];
        else if (std::strcmp(argv[i], "--gradcheck") == 0) do_gradcheck = true;
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) cfg.steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) cfg.log_every = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--hist") == 0 && i + 1 < argc) cfg.hist = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--wd") == 0 && i + 1 < argc) cfg.wd = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--frac") == 0 && i + 1 < argc) cfg.train_frac = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--only-f64") == 0) cfg.only_f64 = true;
        else if (std::strcmp(argv[i], "--skip-f128") == 0) cfg.skip_f128 = true;
        else if (std::strcmp(argv[i], "--skip-f32") == 0) cfg.skip_f32 = true;
        else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
    }

    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open Vulkan device\n");
        return 1;
    }
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::printf("Device: %s (CoopMat=%d)\n",
                crtblas_device_info(ctx)->name, crtblas_device_info(ctx)->has_coop_matrix);

    if (do_gradcheck) {
        int rc = run_gradcheck(ctx);
        crtblas_destroy(ctx);
        return rc;
    }

    Dataset ds = make_dataset(cfg);
    auto init_w = make_bf16_init(cfg);
    std::printf("Smooth (SiLU) L-BFGS on (a+b) mod %d: B_tr=%d, B_va=%d, params=%zu, steps=%d, m=%d, wd=%.6g\n",
                cfg.P, ds.B_tr, ds.B_va, init_w.size(), cfg.steps, cfg.hist, cfg.wd);

    std::vector<StepRecord> h128, h64, h32;
    {
        GpuScratch gpu; gpu.ctx = ctx;

        if (!cfg.only_f64 && !cfg.skip_f128) {
            std::printf("\n--- 1/3: FP128 L-BFGS (GPU crtblas_qgemm_dev) ---\n");
            SmoothGrokModel<f128> m128(cfg, &gpu);
            m128.init_from_bf16_vec(init_w);
            h128 = m128.train_lbfgs(ds, "FP128");
        }

        std::printf("\n--- 2/3: FP64 L-BFGS (GPU crtblas_dgemm_dev) ---\n");
        SmoothGrokModel<double> m64(cfg, &gpu);
        m64.init_from_bf16_vec(init_w);
        h64 = m64.train_lbfgs(ds, "FP64 ");

        if (!cfg.only_f64 && !cfg.skip_f32) {
            std::printf("\n--- 3/3: FP32 L-BFGS (CPU float) ---\n");
            SmoothGrokModel<float> m32(cfg, nullptr);
            m32.init_from_bf16_vec(init_w);
            h32 = m32.train_lbfgs(ds, "FP32 ");
        }
    }

    if (!csv_path.empty()) {
        std::ofstream csv(csv_path);
        csv << "precision,step,fevals,obj,tr_ce,tr_acc,va_ce,va_acc,grad_norm,w_norm,alpha,ls_fails,sy_skips,dir_resets,elapsed_s\n";
        auto dump = [&](const char *nm, const std::vector<StepRecord> &h) {
            for (const auto &r : h) {
                csv << nm << "," << r.step << "," << r.fevals << "," << r.obj << ","
                    << r.tr_ce << "," << r.tr_acc << "," << r.va_ce << "," << r.va_acc << ","
                    << r.grad_norm << "," << r.w_norm << "," << r.alpha << ","
                    << r.ls_fails << "," << r.sy_skips << "," << r.dir_resets << "," << r.elapsed_s << "\n";
            }
        };
        dump("FP128", h128);
        dump("FP64",  h64);
        dump("FP32",  h32);
    }

    crtblas_destroy(ctx);
    return 0;
}
