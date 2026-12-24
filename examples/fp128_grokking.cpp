// FP128 Modular-Arithmetic Grokking Transformer Experiment.
//
// Trains an identical 1-layer Transformer (Nanda et al., ICLR 2023) on full-batch
// modular addition (a + b) mod 97 across five precision regimes starting from
// bit-identical BF16-representable initial weights and dyadic hyperparameters:
//   1. FP128 (exact 34-digit oracle via __float128 + libquadmath + GPU crtblas_qgemm_dev)
//   2. FP128 (shuffled batch order — batch-invariance test)
//   3. FP64  (double + GPU crtblas_dgemm_dev)
//   4. FP32  (float)
//   5. BF16  (standard mixed precision: BF16 matmul/activation inputs, FP32 accumulation & master weights)
//
// Usage:
//   ./build/fp128_grokking --device 4070 --gradcheck
//   ./build/fp128_grokking --device 4070 --steps 3000 --log-every 25 --csv grok.csv
//   ./build/fp128_grokking --device 4070 --steps 1700 --pair fp128 --accurate-grad --csv pair.csv

#include "crtblas.h"

#include <quadmath.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using f128 = __float128;

// Exact IEEE-754 float32 -> bfloat16 round-to-nearest-even (returned as exact float32 value)
inline float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x; // NaN / Inf
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Precision-generic math helpers (zero precision downgrade for f128!)
inline float  m_exp(float x)  { return std::exp(x); }
inline double m_exp(double x) { return std::exp(x); }
inline f128   m_exp(f128 x)   { return expq(x); }

inline float  m_log(float x)  { return std::log(x); }
inline double m_log(double x) { return std::log(x); }
inline f128   m_log(f128 x)   { return logq(x); }

inline float  m_sqrt(float x)  { return std::sqrt(x); }
inline double m_sqrt(double x) { return std::sqrt(x); }
inline f128   m_sqrt(f128 x)   { return sqrtq(x); }

inline float  m_abs(float x)  { return std::fabs(x); }
inline double m_abs(double x) { return std::fabs(x); }
inline f128   m_abs(f128 x)   { return fabsq(x); }

inline double to_f64(float x)  { return static_cast<double>(x); }
inline double to_f64(double x) { return x; }
inline double to_f64(f128 x)   { return static_cast<double>(x); }

struct Config {
    int P = 97;         // prime modulus
    int V = 98;         // 0..P-1 + '=' token
    int T = 3;          // [a, b, '=']
    int D = 128;        // d_model
    int H = 4;          // num heads (DH = 32)
    int D_MLP = 512;    // MLP hidden width
    double train_frac = 0.40;
    int steps = 3000;
    int log_every = 50;
    uint64_t seed = 42;
    // Dyadic hyperparameters: bit-identical across BF16, FP32, FP64, FP128!
    double lr    = 1.0 / 1024.0;          // 2^-10 = 0.0009765625
    double beta1 = 7.0 / 8.0;             // 0.875
    double beta2 = 63.0 / 64.0;           // 0.984375
    double eps   = 1.0 / 134217728.0;     // 2^-27 = 7.450580596923828e-9
    double wd    = 1.0;                   // decoupled weight decay on 2D weights
    bool accurate_grad = false;           // compute p_y - 1 as minus the sum of the other probabilities
};

struct Dataset {
    std::vector<int> tr_tok; // [B_tr * 3]
    std::vector<int> tr_y;   // [B_tr]
    std::vector<int> va_tok; // [B_va * 3]
    std::vector<int> va_y;   // [B_va]
    int B_tr = 0;
    int B_va = 0;
};

Dataset make_dataset(const Config &cfg, uint64_t shuffle_train_seed = 0) {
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

    std::vector<std::pair<int, int>> tr(pairs.begin(), pairs.begin() + ds.B_tr);
    if (shuffle_train_seed != 0) {
        std::mt19937_64 rng2(shuffle_train_seed);
        std::shuffle(tr.begin(), tr.end(), rng2);
    }

    ds.tr_tok.resize(static_cast<size_t>(ds.B_tr) * 3);
    ds.tr_y.resize(static_cast<size_t>(ds.B_tr));
    for (int i = 0; i < ds.B_tr; ++i) {
        ds.tr_tok[i * 3 + 0] = tr[i].first;
        ds.tr_tok[i * 3 + 1] = tr[i].second;
        ds.tr_tok[i * 3 + 2] = cfg.P;
        ds.tr_y[i] = (tr[i].first + tr[i].second) % cfg.P;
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

// Deterministic OpenMP float32 GEMM (optionally rounding inputs to BF16 first for mixed-BF16 mode)
void cpu_sgemm(bool ta, bool tb, int M, int N, int K,
               const float *A, int lda, const float *B, int ldb,
               float *C, int ldc, bool bf16_inputs) {
    std::vector<float> Ab, Bb;
    const float *Ap = A, *Bp = B;
    if (bf16_inputs) {
        int a_out = ta ? K : M, a_in = ta ? M : K;
        int b_out = tb ? N : K, b_in = tb ? K : N;
        Ab.resize(static_cast<size_t>(a_out) * a_in);
        Bb.resize(static_cast<size_t>(b_out) * b_in);
        for (int i = 0; i < a_out; ++i)
            for (int j = 0; j < a_in; ++j)
                Ab[i * a_in + j] = round_bf16(A[i * lda + j]);
        for (int i = 0; i < b_out; ++i)
            for (int j = 0; j < b_in; ++j)
                Bb[i * b_in + j] = round_bf16(B[i * ldb + j]);
        Ap = Ab.data(); lda = a_in;
        Bp = Bb.data(); ldb = b_in;
    }

    // Transpose B into contiguous N x K for fast vectorized dot products (deterministic k=0..K-1 order)
    std::vector<float> Bt(static_cast<size_t>(N) * K);
    if (!tb) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                Bt[static_cast<size_t>(n) * K + k] = Bp[static_cast<size_t>(k) * ldb + n];
    } else {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n)
            std::memcpy(Bt.data() + static_cast<size_t>(n) * K,
                        Bp + static_cast<size_t>(n) * ldb,
                        static_cast<size_t>(K) * sizeof(float));
    }

    std::vector<float> At;
    if (ta) {
        At.resize(static_cast<size_t>(M) * K);
#pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                At[static_cast<size_t>(m) * K + k] = Ap[static_cast<size_t>(k) * lda + m];
    }

#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *arow = ta ? (At.data() + static_cast<size_t>(m) * K)
                               : (Ap + static_cast<size_t>(m) * lda);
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

// Reusable GPU buffer pool for FP64/FP128 GPU-resident matmuls
struct GpuScratch {
    crtblas_ctx_t *ctx = nullptr;
    GpuBuf X0, X0_p2, Q2, K, V, Ctx, O2, X1, Pre, H, X2, Logits;
    GpuBuf dLogits, dX2, dH, dPre, dX1, dCtx, dQ2, dK, dV, dTmp;
    GpuBuf W_Q, W_K, W_V, W_O, W_1, W_2, W_U, dW;
    double gemm_s = 0.0;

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
        auto t0 = std::chrono::steady_clock::now();
        crtblas_status_t rc = crtblas_dgemm_dev(
            ctx, CRTBLAS_ROW_MAJOR, ta ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            tb ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            M, N, K, 1.0, A.buf, lda, B.buf, ldb, 0.0, C.buf, ldc, nullptr);
        gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_dgemm_dev failed (rc=%d) for %dx%dx%d\n", (int)rc, M, N, K);
            std::exit(1);
        }
    }
    void gemm_f128(bool ta, bool tb, int M, int N, int K,
                   const GpuBuf &A, int lda, const GpuBuf &B, int ldb, GpuBuf &C, int ldc) {
        C.ensure(ctx, static_cast<size_t>(M) * N * sizeof(crtblas_f128_t));
        crtblas_f128_t one{0ull, 0x3FFF000000000000ull}, zero{0ull, 0ull};
        auto t0 = std::chrono::steady_clock::now();
        crtblas_status_t rc = crtblas_qgemm_dev(
            ctx, CRTBLAS_ROW_MAJOR, ta ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            tb ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS,
            M, N, K, one, A.buf, lda, B.buf, ldb, zero, C.buf, ldc, nullptr);
        gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc != CRTBLAS_OK) {
            std::fprintf(stderr, "FATAL: crtblas_qgemm_dev failed (rc=%d) for %dx%dx%d\n", (int)rc, M, N, K);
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

struct StepMetrics {
    int step = 0;
    double train_loss = 0.0;
    double train_acc = 0.0;
    double val_loss = 0.0;
    double val_acc = 0.0;
    std::vector<f128> weights_f128; // snapshot for exact comparison against FP128 oracle
    std::vector<int> val_preds;     // argmax predictions on validation set
    std::vector<f128> val_logits_sample; // first 64 val samples logits
};

template <typename T>
struct GrokModel {
    Config cfg;
    bool bf16_mode = false; // only used when T == float
    GpuScratch *gpu = nullptr; // non-null for double / f128

    // Flat parameter vector (all weights + biases in fixed deterministic order)
    std::vector<T> params, grads, m1, m2;
    std::vector<ParamTensor> meta;
    int t_step = 0;

    // Indices into meta
    size_t oWE, oWpos, oWQ, oWK, oWV, oWO, oW1, ob1, oW2, ob2, oWU;

    // Reusable activation/gradient buffers
    std::vector<T> X0, X0_p2, Q2, K, V, Att, Ctx, O2, X1, Pre, H, M_out, X2, Logits;
    std::vector<T> dLogits, dX2, dH, dPre, dX1, dX1_mlp, dCtx, dQ2, dK, dV, dX0_q2, dX0_k, dX0_v;
    std::vector<T> dW_tmp;

    explicit GrokModel(const Config &c, bool bf16 = false, GpuScratch *g = nullptr)
        : cfg(c), bf16_mode(bf16), gpu(g) {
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
        m1.assign(params.size(), T(0));
        m2.assign(params.size(), T(0));
    }

    // Initialize from exact BF16-representable float vector (bit-identical across all precisions!)
    void init_from_bf16_vec(const std::vector<float> &init_w) {
        for (size_t i = 0; i < params.size(); ++i) params[i] = static_cast<T>(init_w[i]);
        std::fill(m1.begin(), m1.end(), T(0));
        std::fill(m2.begin(), m2.end(), T(0));
        t_step = 0;
    }

    inline T quant(T x) const {
        if constexpr (std::is_same_v<T, float>) {
            return bf16_mode ? round_bf16(x) : x;
        }
        return x;
    }

    void quant_vec(std::vector<T> &v) const {
        if constexpr (std::is_same_v<T, float>) {
            if (!bf16_mode) return;
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < v.size(); ++i) v[i] = round_bf16(v[i]);
        }
    }

    // Host GEMM wrapper for float (CPU OpenMP)
    void host_gemm(bool ta, bool tb, int M, int N, int K,
                   const T *A, int lda, const T *B, int ldb, T *C, int ldc) {
        if constexpr (std::is_same_v<T, float>) {
            cpu_sgemm(ta, tb, M, N, K, A, lda, B, ldb, C, ldc, bf16_mode);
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

    // Forward pass; returns (loss, accuracy). Also populates activations needed for backward if need_grad.
    std::pair<T, double> forward(const int *tok, const int *y, int B, bool need_grad,
                                 std::vector<int> *preds_out = nullptr) {
        const int D = cfg.D, Hn = cfg.H, DH = D / Hn, M = cfg.D_MLP, P = cfg.P;
        const size_t BD = static_cast<size_t>(B) * D;
        const size_t B3D = static_cast<size_t>(B) * 3 * D;
        const size_t BM = static_cast<size_t>(B) * M;
        const size_t BP = static_cast<size_t>(B) * P;

        X0.resize(B3D);
        X0_p2.resize(BD);
        Q2.resize(BD);
        K.resize(B3D);
        V.resize(B3D);
        Att.resize(static_cast<size_t>(B) * Hn * 3);
        Ctx.resize(BD);
        O2.resize(BD);
        X1.resize(BD);
        Pre.resize(BM);
        H.resize(BM);
        M_out.resize(BD);
        X2.resize(BD);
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
                for (int j = 0; j < D; ++j) dst[j] = quant(erow[j] + prow[j]);
            }
            std::memcpy(X0_p2.data() + static_cast<size_t>(b) * D,
                        X0.data() + static_cast<size_t>(b * 3 + 2) * D,
                        static_cast<size_t>(D) * sizeof(T));
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, D, X0_p2.data(), D, params.data() + oWQ, D, Q2.data(), D);
            host_gemm(false, false, 3 * B, D, D, X0.data(), D, params.data() + oWK, D, K.data(), D);
            host_gemm(false, false, 3 * B, D, D, X0.data(), D, params.data() + oWV, D, V.data(), D);
            quant_vec(Q2); quant_vec(K); quant_vec(V);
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

        // Attention at position 2 across Hn heads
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
                    s[p] = quant(dot * inv_sqrt_dh);
                }
                T smax = s[0];
                if (s[1] > smax) smax = s[1];
                if (s[2] > smax) smax = s[2];
                T e0 = m_exp(s[0] - smax), e1 = m_exp(s[1] - smax), e2 = m_exp(s[2] - smax);
                T esum = e0 + e1 + e2;
                T a0 = quant(e0 / esum), a1 = quant(e1 / esum), a2 = quant(e2 / esum);
                T *arow = Att.data() + static_cast<size_t>(b * Hn + h) * 3;
                arow[0] = a0; arow[1] = a1; arow[2] = a2;

                const T *v0 = V.data() + static_cast<size_t>(b * 3 + 0) * D + h * DH;
                const T *v1 = V.data() + static_cast<size_t>(b * 3 + 1) * D + h * DH;
                const T *v2 = V.data() + static_cast<size_t>(b * 3 + 2) * D + h * DH;
                T *crow = Ctx.data() + static_cast<size_t>(b) * D + h * DH;
                for (int k = 0; k < DH; ++k) {
                    crow[k] = quant(a0 * v0[k] + a1 * v1[k] + a2 * v2[k]);
                }
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, D, Ctx.data(), D, params.data() + oWO, D, O2.data(), D);
            for (size_t i = 0; i < BD; ++i) X1[i] = quant(X0_p2[i] + quant(O2[i]));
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

        // MLP bias1 + ReLU
        const T *b1 = params.data() + ob1;
#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            T *prow = Pre.data() + static_cast<size_t>(b) * M;
            T *hrow = H.data() + static_cast<size_t>(b) * M;
            for (int j = 0; j < M; ++j) {
                T v = quant(prow[j] + b1[j]);
                prow[j] = v;
                hrow[j] = (v > T(0)) ? v : T(0);
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, false, B, D, M, H.data(), M, params.data() + oW2, D, M_out.data(), D);
            const T *b2 = params.data() + ob2;
#pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < D; ++j) {
                    size_t idx = static_cast<size_t>(b) * D + j;
                    X2[idx] = quant(X1[idx] + quant(M_out[idx] + b2[j]));
                }
            }
            host_gemm(false, false, B, P, D, X2.data(), D, params.data() + oWU, P, Logits.data(), P);
        } else {
            gpu->upload(gpu->H, H);
            dev_gemm(false, false, B, D, M, gpu->H, M, gpu->W_2, D, gpu->O2, D);
            gpu->download(gpu->O2, M_out);
            const T *b2 = params.data() + ob2;
#pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < D; ++j) {
                    size_t idx = static_cast<size_t>(b) * D + j;
                    X2[idx] = X1[idx] + M_out[idx] + b2[j];
                }
            }
            gpu->upload(gpu->X2, X2);
            dev_gemm(false, false, B, P, D, gpu->X2, D, gpu->W_U, P, gpu->Logits, P);
            gpu->download(gpu->Logits, Logits);
        }

        // Cross-entropy loss + dLogits (deterministic summation over b=0..B-1)
        if (need_grad) dLogits.resize(BP);
        if (preds_out) preds_out->resize(static_cast<size_t>(B));
        std::vector<T> sample_losses(static_cast<size_t>(B));
        std::vector<int> correct(static_cast<size_t>(B), 0);
        const T invB = T(1) / static_cast<T>(B);

#pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            const T *lrow = Logits.data() + static_cast<size_t>(b) * P;
            T lmax = lrow[0];
            int best = 0;
            for (int c = 1; c < P; ++c) {
                if (lrow[c] > lmax) { lmax = lrow[c]; best = c; }
            }
            if (preds_out) (*preds_out)[b] = best;
            if (best == y[b]) correct[b] = 1;

            T zsum = T(0);
            for (int c = 0; c < P; ++c) zsum += m_exp(lrow[c] - lmax);
            sample_losses[b] = -(lrow[y[b]] - lmax) + m_log(zsum);

            if (need_grad) {
                T *dl = dLogits.data() + static_cast<size_t>(b) * P;
                for (int c = 0; c < P; ++c) {
                    T prob = m_exp(lrow[c] - lmax) / zsum;
                    dl[c] = quant((prob - (c == y[b] ? T(1) : T(0))) * invB);
                }
                if (cfg.accurate_grad) { // p_y - 1 cancels once p_y is close to 1
                    T others = T(0);
                    for (int c = 0; c < P; ++c) if (c != y[b]) others += m_exp(lrow[c] - lmax);
                    dl[y[b]] = quant(-(others / zsum) * invB);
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

    void backward(const int *tok, int B) {
        const int D = cfg.D, Hn = cfg.H, DH = D / Hn, M = cfg.D_MLP, P = cfg.P;
        const size_t BD = static_cast<size_t>(B) * D;
        const size_t B3D = static_cast<size_t>(B) * 3 * D;
        const size_t BM = static_cast<size_t>(B) * M;

        std::fill(grads.begin(), grads.end(), T(0));
        dX2.resize(BD);
        dH.resize(BM);
        dPre.resize(BM);
        dX1.resize(BD);
        dX1_mlp.resize(BD);
        dCtx.resize(BD);
        dQ2.resize(BD);
        dK.resize(B3D);
        dV.resize(B3D);
        dX0_q2.resize(BD);
        dX0_k.resize(B3D);
        dX0_v.resize(B3D);

        // 1. Unembed backward: dX2 = dLogits @ W_U^T, dW_U = X2^T @ dLogits
        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, P, dLogits.data(), P, params.data() + oWU, P, dX2.data(), D);
            host_gemm(true, false, D, P, B, X2.data(), D, dLogits.data(), P, grads.data() + oWU, P);
            quant_vec(dX2);
        } else {
            gpu->upload(gpu->dLogits, dLogits);
            dev_gemm(false, true, B, D, P, gpu->dLogits, P, gpu->W_U, P, gpu->dX2, D);
            dev_gemm(true, false, D, P, B, gpu->X2, D, gpu->dLogits, P, gpu->dW, P);
            dW_tmp.resize(static_cast<size_t>(D) * P);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWU, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dX2, dX2);
        }

        // 2. MLP backward: dM = dX2; db2 = sum_b dM; dH = dM @ W_2^T; dW_2 = H^T @ dM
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
            // gpu->dX2 and gpu->H are already resident on GPU!
            dev_gemm(false, true, B, M, D, gpu->dX2, D, gpu->W_2, D, gpu->dH, M);
            dev_gemm(true, false, M, D, B, gpu->H, M, gpu->dX2, D, gpu->dW, D);
            dW_tmp.resize(static_cast<size_t>(M) * D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oW2, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dH, dH);
        }

        // ReLU backward + db1
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < BM; ++i) dPre[i] = (Pre[i] > T(0)) ? quant(dH[i]) : T(0);
        T *gb1 = grads.data() + ob1;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < M; ++j) {
            T acc = T(0);
            for (int b = 0; b < B; ++b) acc += dPre[static_cast<size_t>(b) * M + j];
            gb1[j] = acc;
        }

        // dX1_mlp = dPre @ W_1^T; dW_1 = X1^T @ dPre; dX1 = dX2 + dX1_mlp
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
        for (size_t i = 0; i < BD; ++i) dX1[i] = quant(dX2[i] + quant(dX1_mlp[i]));

        // 3. Attention output projection backward: dCtx = dX1 @ W_O^T; dW_O = Ctx^T @ dX1
        if constexpr (std::is_same_v<T, float>) {
            host_gemm(false, true, B, D, D, dX1.data(), D, params.data() + oWO, D, dCtx.data(), D);
            host_gemm(true, false, D, D, B, Ctx.data(), D, dX1.data(), D, grads.data() + oWO, D);
            quant_vec(dCtx);
        } else {
            gpu->upload(gpu->dX1, dX1);
            dev_gemm(false, true, B, D, D, gpu->dX1, D, gpu->W_O, D, gpu->dCtx, D);
            dev_gemm(true, false, D, D, B, gpu->Ctx, D, gpu->dX1, D, gpu->dW, D);
            dW_tmp.resize(static_cast<size_t>(D) * D);
            gpu->download(gpu->dW, dW_tmp);
            std::memcpy(grads.data() + oWO, dW_tmp.data(), dW_tmp.size() * sizeof(T));
            gpu->download(gpu->dCtx, dCtx);
        }

        // 4. Attention backward (exact softmax Jacobian)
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
                        dvr[k] = quant(ar[p] * dc[k]);
                    }
                    datt[p] = dot;
                }
                T da_dot = ar[0] * datt[0] + ar[1] * datt[1] + ar[2] * datt[2];
                T ds[3];
                for (int p = 0; p < 3; ++p) ds[p] = quant(ar[p] * (datt[p] - da_dot) * inv_sqrt_dh);

                T *dqr = dQ2.data() + static_cast<size_t>(b) * D + h * DH;
                for (int k = 0; k < DH; ++k) {
                    T k0 = K[static_cast<size_t>(b * 3 + 0) * D + h * DH + k];
                    T k1 = K[static_cast<size_t>(b * 3 + 1) * D + h * DH + k];
                    T k2 = K[static_cast<size_t>(b * 3 + 2) * D + h * DH + k];
                    dqr[k] = quant(ds[0] * k0 + ds[1] * k1 + ds[2] * k2);
                }
                for (int p = 0; p < 3; ++p) {
                    T *dkr = dK.data() + static_cast<size_t>(b * 3 + p) * D + h * DH;
                    for (int k = 0; k < DH; ++k) dkr[k] = quant(ds[p] * qr[k]);
                }
            }
        }

        // 5. Q, K, V projection backward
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

        // 6. Scatter-add into dW_E and dW_pos (deterministic fixed loop order over b=0..B-1!)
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

    void adamw_step() {
        ++t_step;
        const T lr = static_cast<T>(cfg.lr);
        const T b1 = static_cast<T>(cfg.beta1);
        const T b2 = static_cast<T>(cfg.beta2);
        const T eps = static_cast<T>(cfg.eps);
        const T wd = static_cast<T>(cfg.wd);

        T b1_pow = T(1), b2_pow = T(1);
        for (int i = 0; i < t_step; ++i) { b1_pow *= b1; b2_pow *= b2; }
        const T inv_bc1 = T(1) / (T(1) - b1_pow);
        const T inv_bc2 = T(1) / (T(1) - b2_pow);

        for (const auto &pt : meta) {
            const T decay_factor = pt.decay ? (T(1) - lr * wd) : T(1);
#pragma omp parallel for schedule(static)
            for (size_t i = pt.offset; i < pt.offset + pt.count; ++i) {
                T g = grads[i];
                T nm1 = b1 * m1[i] + (T(1) - b1) * g;
                T nm2 = b2 * m2[i] + (T(1) - b2) * g * g;
                m1[i] = nm1;
                m2[i] = nm2;
                T mhat = nm1 * inv_bc1;
                T vhat = nm2 * inv_bc2;
                params[i] = params[i] * decay_factor - lr * mhat / (m_sqrt(vhat) + eps);
            }
        }
    }

    std::vector<f128> snapshot_f128() const {
        std::vector<f128> out(params.size());
        for (size_t i = 0; i < params.size(); ++i) out[i] = static_cast<f128>(params[i]);
        return out;
    }

    std::vector<StepMetrics> train(const Dataset &ds, const char *label) {
        std::vector<StepMetrics> hist;
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step <= cfg.steps; ++step) {
            bool log_now = (step == 0 || step == cfg.steps || (step % cfg.log_every == 0));
            auto [tr_loss, tr_acc] = forward(ds.tr_tok.data(), ds.tr_y.data(), ds.B_tr, step < cfg.steps);
            if (step < cfg.steps) {
                backward(ds.tr_tok.data(), ds.B_tr);
            }
            if (log_now) {
                std::vector<int> preds;
                auto [va_loss, va_acc] = forward(ds.va_tok.data(), ds.va_y.data(), ds.B_va, false, &preds);
                StepMetrics sm;
                sm.step = step;
                sm.train_loss = to_f64(tr_loss);
                sm.train_acc = tr_acc;
                sm.val_loss = to_f64(va_loss);
                sm.val_acc = va_acc;
                sm.weights_f128 = snapshot_f128();
                sm.val_preds = std::move(preds);
                int ns = std::min(ds.B_va, 64);
                sm.val_logits_sample.resize(static_cast<size_t>(ns) * cfg.P);
                for (size_t i = 0; i < sm.val_logits_sample.size(); ++i)
                    sm.val_logits_sample[i] = static_cast<f128>(Logits[i]);
                hist.push_back(std::move(sm));
                if (step == 0 || step == cfg.steps || (step % (cfg.log_every * 5) == 0)) {
                    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("[%s] step %4d | tr_loss=%.4e acc=%5.1f%% | va_loss=%.4e acc=%5.1f%% | %.1fs\n",
                                label, step, hist.back().train_loss, 100.0 * tr_acc,
                                hist.back().val_loss, 100.0 * va_acc, elapsed);
                    std::fflush(stdout);
                }
            }
            if (step < cfg.steps) {
                adamw_step();
            }
        }
        return hist;
    }
};

std::vector<float> make_bf16_init(const Config &cfg) {
    GrokModel<float> tmp(cfg);
    std::vector<float> w(tmp.params.size(), 0.0f);
    std::mt19937_64 rng(cfg.seed + 1000);
    for (const auto &pt : tmp.meta) {
        if (!pt.decay) continue; // biases start at exact 0
        double std_dev = 1.0 / std::sqrt(static_cast<double>(cfg.D));
        std::normal_distribution<double> nd(0.0, std_dev);
        for (size_t i = pt.offset; i < pt.offset + pt.count; ++i) {
            w[i] = round_bf16(static_cast<float>(nd(rng)));
        }
    }
    return w;
}

int run_gradcheck(crtblas_ctx_t *ctx, bool accurate_grad) {
    Config cfg;
    cfg.accurate_grad = accurate_grad;
    cfg.P = 11; cfg.V = 12; cfg.D = 32; cfg.H = 4; cfg.D_MLP = 64;
    cfg.train_frac = 0.25;
    Dataset ds = make_dataset(cfg);
    auto init_w = make_bf16_init(cfg);

    GpuScratch gpu; gpu.ctx = ctx;
    GrokModel<f128> m(cfg, false, &gpu);
    m.init_from_bf16_vec(init_w);
    m.forward(ds.tr_tok.data(), ds.tr_y.data(), ds.B_tr, true);
    m.backward(ds.tr_tok.data(), ds.B_tr);
    std::vector<f128> anal = m.grads;

    const f128 h = 1.0e-12Q;
    std::mt19937_64 rng(7);
    double worst_rel = 0.0;
    for (const auto &pt : m.meta) {
        double max_t_rel = 0.0;
        // Check 3 random indices per parameter tensor
        for (int s = 0; s < 3; ++s) {
            size_t idx = pt.offset + (rng() % pt.count);
            f128 orig = m.params[idx];
            m.params[idx] = orig + h;
            f128 lp = m.forward(ds.tr_tok.data(), ds.tr_y.data(), ds.B_tr, false).first;
            m.params[idx] = orig - h;
            f128 lm = m.forward(ds.tr_tok.data(), ds.tr_y.data(), ds.B_tr, false).first;
            m.params[idx] = orig;

            f128 num = (lp - lm) / (2.0Q * h);
            f128 diff = fabsq(num - anal[idx]);
            f128 denom = fmaxq(fabsq(num) + fabsq(anal[idx]), 1.0e-30Q);
            double rel = static_cast<double>(diff / denom);
            if (rel > max_t_rel) max_t_rel = rel;
            if (rel > worst_rel) worst_rel = rel;
        }
        std::printf("  gradcheck %-6s : max_rel_err = %.3e\n", pt.name.c_str(), max_t_rel);
    }
    if (worst_rel > 1e-16) {
        std::fprintf(stderr, "FAIL: FP128 gradcheck worst_rel = %.3e\n", worst_rel);
        return 1;
    }
    std::printf("PASS FP128 finite-difference gradcheck (worst_rel = %.3e across all 11 tensors)!\n", worst_rel);
    return 0;
}

double rel_weight_dist(const std::vector<f128> &a, const std::vector<f128> &b) {
    f128 num = 0.0Q, den = 0.0Q;
    for (size_t i = 0; i < a.size(); ++i) {
        f128 d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return static_cast<double>(sqrtq(num / den));
}

double max_logit_diff(const std::vector<f128> &a, const std::vector<f128> &b) {
    f128 mx = 0.0Q;
    for (size_t i = 0; i < a.size(); ++i) {
        f128 d = fabsq(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return static_cast<double>(mx);
}

int pred_disagreements(const std::vector<int> &a, const std::vector<int> &b) {
    int cnt = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++cnt;
    return cnt;
}

// Train on the normal and on the shuffled training set, and print how the difference between them grows.
template <typename T>
void run_pair(const Config &cfg, crtblas_ctx_t *ctx, const Dataset &ds, const Dataset &ds_shuf,
              const std::vector<float> &init_w, const char *name, std::ofstream &csv) {
    GpuScratch gpu; gpu.ctx = ctx;
    std::vector<StepMetrics> h[2];
    for (int i = 0; i < 2; ++i) {
        GrokModel<T> m(cfg, false, &gpu);
        m.init_from_bf16_vec(init_w);
        h[i] = m.train(i ? ds_shuf : ds, (std::string(name) + (i ? "-S" : "  ")).c_str());
    }
    const char *grad = cfg.accurate_grad ? "accurate" : "standard";
    std::printf("\n%s, %s target gradient\n%5s | %9s | %7s | %10s %7s | %s\n", name, grad,
                "Step", "dW", "growth", "tr_loss", "va_acc", "disagreements");
    double prev = 0.0;
    for (size_t i = 0; i < h[0].size(); ++i) {
        const double dw = rel_weight_dist(h[1][i].weights_f128, h[0][i].weights_f128);
        const double dl = max_logit_diff(h[1][i].val_logits_sample, h[0][i].val_logits_sample);
        const int dis = pred_disagreements(h[1][i].val_preds, h[0][i].val_preds);
        std::printf("%5d | %9.2e | x%6.2f | %10.3e %6.1f%% | %d\n", h[0][i].step, dw, prev > 0.0 ? dw / prev : 0.0,
                    h[0][i].train_loss, 100.0 * h[0][i].val_acc, dis);
        if (csv.is_open()) {
            csv << name << "," << grad << "," << h[0][i].step << "," << h[0][i].train_loss << "," << h[0][i].val_loss
                << "," << h[0][i].val_acc << "," << dw << "," << dl << "," << dis << "\n";
        }
        prev = dw;
    }
    std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
    const char *dev = nullptr;
    bool do_gradcheck = false;
    Config cfg;
    std::string csv_path, pair;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev = argv[++i];
        else if (std::strcmp(argv[i], "--gradcheck") == 0) do_gradcheck = true;
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) cfg.steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) cfg.log_every = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--frac") == 0 && i + 1 < argc) cfg.train_frac = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--wd") == 0 && i + 1 < argc) cfg.wd = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--lr") == 0 && i + 1 < argc) cfg.lr = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--accurate-grad") == 0) cfg.accurate_grad = true;
        else if (std::strcmp(argv[i], "--pair") == 0 && i + 1 < argc) pair = argv[++i];
        else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
    }

    if (!pair.empty() && pair != "fp128" && pair != "fp64") {
        std::fprintf(stderr, "--pair needs fp128 or fp64\n");
        return 1;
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
        int rc = run_gradcheck(ctx, cfg.accurate_grad);
        crtblas_destroy(ctx);
        return rc;
    }

    Dataset ds = make_dataset(cfg);
    Dataset ds_shuf = make_dataset(cfg, /*shuffle_train_seed=*/9999);
    auto init_w = make_bf16_init(cfg);
    std::printf("Modular addition (a+b) mod %d: B_train=%d, B_val=%d, params=%zu, steps=%d, wd=%.2f, lr=%.6f\n",
                cfg.P, ds.B_tr, ds.B_va, init_w.size(), cfg.steps, cfg.wd, cfg.lr);

    if (!pair.empty()) {
        std::ofstream csv;
        if (!csv_path.empty()) {
            csv.open(csv_path);
            csv << "precision,target_gradient,step,tr_loss,va_loss,va_acc,dw_shuffled,dl_shuffled,dis_shuffled\n";
        }
        if (pair == "fp128") run_pair<f128>(cfg, ctx, ds, ds_shuf, init_w, "FP128", csv);
        else run_pair<double>(cfg, ctx, ds, ds_shuf, init_w, "FP64", csv);
        crtblas_destroy(ctx);
        return 0;
    }

    {
    GpuScratch gpu; gpu.ctx = ctx;

    std::printf("\n--- 1/5: FP128 Exact Oracle (GPU crtblas_qgemm_dev) ---\n");
    GrokModel<f128> m_f128(cfg, false, &gpu);
    m_f128.init_from_bf16_vec(init_w);
    auto h_f128 = m_f128.train(ds, "FP128 ");

    std::printf("\n--- 2/5: FP128 Shuffled Batch Order (Batch-Invariance Test) ---\n");
    GrokModel<f128> m_f128s(cfg, false, &gpu);
    m_f128s.init_from_bf16_vec(init_w);
    auto h_f128s = m_f128s.train(ds_shuf, "F128-S");

    std::printf("\n--- 3/5: FP64 (GPU crtblas_dgemm_dev) ---\n");
    GrokModel<double> m_f64(cfg, false, &gpu);
    m_f64.init_from_bf16_vec(init_w);
    auto h_f64 = m_f64.train(ds, "FP64  ");

    std::printf("\n--- 4/5: FP32 (CPU float) ---\n");
    GrokModel<float> m_f32(cfg, false, nullptr);
    m_f32.init_from_bf16_vec(init_w);
    auto h_f32 = m_f32.train(ds, "FP32  ");

    std::printf("\n--- 5/5: BF16 Mixed Precision (BF16 inputs, FP32 accum/master) ---\n");
    GrokModel<float> m_bf16(cfg, true, nullptr);
    m_bf16.init_from_bf16_vec(init_w);
    auto h_bf16 = m_bf16.train(ds, "BF16  ");

    std::printf("\n=== Trajectory Divergence vs. Exact FP128 Oracle ===\n");
    std::printf("%5s | %9s %9s %9s %9s | %6s %6s %6s %6s | %5s %5s %5s %5s\n",
                "Step", "dW_F128S", "dW_FP64", "dW_FP32", "dW_BF16",
                "vaF128", "vaF64", "vaF32", "vaBF16",
                "disS", "dis64", "dis32", "dis16");
    std::printf("------+-------------------------------------------+-------------------------------+-------------------------\n");

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "step,tr_loss_f128,va_loss_f128,va_acc_f128,va_acc_f128s,va_acc_f64,va_acc_f32,va_acc_bf16,"
            << "dw_f128s,dw_f64,dw_f32,dw_bf16,dl_f128s,dl_f64,dl_f32,dl_bf16,dis_f128s,dis_f64,dis_f32,dis_bf16\n";
    }

    for (size_t i = 0; i < h_f128.size(); ++i) {
        double dws  = rel_weight_dist(h_f128s[i].weights_f128, h_f128[i].weights_f128);
        double dw64 = rel_weight_dist(h_f64[i].weights_f128,   h_f128[i].weights_f128);
        double dw32 = rel_weight_dist(h_f32[i].weights_f128,   h_f128[i].weights_f128);
        double dw16 = rel_weight_dist(h_bf16[i].weights_f128,  h_f128[i].weights_f128);
        double dls  = max_logit_diff(h_f128s[i].val_logits_sample, h_f128[i].val_logits_sample);
        double dl64 = max_logit_diff(h_f64[i].val_logits_sample,   h_f128[i].val_logits_sample);
        double dl32 = max_logit_diff(h_f32[i].val_logits_sample,   h_f128[i].val_logits_sample);
        double dl16 = max_logit_diff(h_bf16[i].val_logits_sample,  h_f128[i].val_logits_sample);
        int diss  = pred_disagreements(h_f128s[i].val_preds, h_f128[i].val_preds);
        int dis64 = pred_disagreements(h_f64[i].val_preds,   h_f128[i].val_preds);
        int dis32 = pred_disagreements(h_f32[i].val_preds,   h_f128[i].val_preds);
        int dis16 = pred_disagreements(h_bf16[i].val_preds,  h_f128[i].val_preds);

        std::printf("%5d | %9.2e %9.2e %9.2e %9.2e | %5.1f%% %5.1f%% %5.1f%% %5.1f%% | %5d %5d %5d %5d\n",
                    h_f128[i].step, dws, dw64, dw32, dw16,
                    100.0 * h_f128[i].val_acc, 100.0 * h_f64[i].val_acc,
                    100.0 * h_f32[i].val_acc,  100.0 * h_bf16[i].val_acc,
                    diss, dis64, dis32, dis16);
        if (csv) {
            csv << h_f128[i].step << "," << h_f128[i].train_loss << "," << h_f128[i].val_loss << ","
                << h_f128[i].val_acc << "," << h_f128s[i].val_acc << "," << h_f64[i].val_acc << ","
                << h_f32[i].val_acc << "," << h_bf16[i].val_acc << ","
                << dws << "," << dw64 << "," << dw32 << "," << dw16 << ","
                << dls << "," << dl64 << "," << dl32 << "," << dl16 << ","
                << diss << "," << dis64 << "," << dis32 << "," << dis16 << "\n";
        }
    }
    } // release GpuScratch buffers before crtblas_destroy

    crtblas_destroy(ctx);
    return 0;
}
