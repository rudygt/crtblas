// All eigenvalues and eigenvectors of a dense symmetric FP128 (binary128) matrix.
//
// LAPACK computes an ordinary FP64 eigendecomposition on the CPU, then a few refinement steps bring
// it to FP128 accuracy. Each step is four matrix products, which run on the GPU through crtblas_qgemm.
//
// Method: T. Ogita and K. Aishima, "Iterative refinement for symmetric eigenvalue decomposition",
// Japan J. Indust. Appl. Math. 35 (2018) and 36 (2019). The error is roughly squared at every step.
// Eigenvalues too close for the current accuracy to separate are handled as a group: the matrix is
// projected onto the group, shifted, and that small problem is solved in FP64. This resolves gaps
// far below FP64 precision.
//
// Needs LAPACK (dsyevd) unless another FP64 eigensolver is passed to eigh().

#ifndef CRTBLAS_EXAMPLE_FP128_EIGEN_HPP
#define CRTBLAS_EXAMPLE_FP128_EIGEN_HPP

#include "crtblas.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

extern "C" void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
                        double *w, double *work, const int *lwork, int *iwork, const int *liwork,
                        int *info, size_t, size_t);

namespace fp128_eigen {

typedef __float128 quad;
static_assert(sizeof(quad) == sizeof(crtblas_f128_t), "binary128 layout mismatch");

// The few functions needed from libquadmath, so that binary packages do not have to include it.
inline quad magnitude(quad x) { return x < 0 ? -x : x; }

inline int biased_exponent(quad x) {
    uint64_t words[2];
    std::memcpy(words, &x, sizeof x);
    return static_cast<int>(words[1] >> 48) & 0x7fff;
}

inline bool is_finite(quad x) { return biased_exponent(x) != 0x7fff; }

// x * 2^e
inline quad scale(quad x, int e) {
    for (; e > 1000; e -= 1000) x *= std::ldexp(1.0, 1000);
    for (; e < -1000; e += 1000) x *= std::ldexp(1.0, -1000);
    return x * std::ldexp(1.0, e);
}

// The e for which 0.5 <= |x| / 2^e < 1. x must be finite and not zero.
inline int exponent_of(quad x) {
    const int e = biased_exponent(x);
    return e ? e - 16382 : biased_exponent(scale(x, 200)) - 16382 - 200; // subnormal numbers have e = 0
}

enum class Status {
    Ok,
    InvalidInput, // n out of range, or NaN/Inf in A
    LapackError,  // the FP64 eigensolver failed
    GemmError,    // crtblas_qgemm refused the call (usually: too large for this device)
    NotConverged
};

struct Stats {
    int steps = 0;
    int gemm_calls = 0;
    double fp64_s = 0.0; // LAPACK
    double gemm_s = 0.0; // crtblas_qgemm, including transfers
    double total_s = 0.0;
};

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// FP64 eigendecomposition. On return the j-th eigenvector is a[j * n + i], i = 0..n-1.
inline bool eigh_fp64(int n, std::vector<double> &a, std::vector<double> &w) {
    int lwork = 1 + 6 * n + 2 * n * n, liwork = 3 + 5 * n, info = 0;
    std::vector<double> work(static_cast<size_t>(lwork));
    std::vector<int> iwork(static_cast<size_t>(liwork));
    w.resize(static_cast<size_t>(n));
    dsyevd_("V", "L", &n, a.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
    return info == 0;
}

// Same contract as eigh_fp64: overwrite a with the eigenvectors, fill w, return false on failure.
typedef std::function<bool(int, std::vector<double> &, std::vector<double> &)> Fp64Eigh;

// A: n x n, both triangles filled. w: n eigenvalues, ascending. Z: n x n row-major, eigenvector j in
// column j. The context must be in CRTBLAS_ACCURACY_FAST mode (the default for crtblas_create).
inline Status eigh(crtblas_ctx_t *ctx, int n, const quad *A, quad *w, quad *Z,
                   Stats *stats = nullptr, bool verbose = false,
                   const Fp64Eigh &fp64_solver = eigh_fp64) {
    const int kMaxSteps = 12;
    const double kConverged = 1e-17; // the update then leaves an error of about 1e-34
    const double kResolved = 1e-6;   // largest rotation treated as a small correction
    const int kMinGpuGroup = 32;

    if (!ctx || !A || !w || !Z || n < 1 || n > 32000) return Status::InvalidInput;
    const double t_start = now_s();
    Stats st;
    const size_t N = static_cast<size_t>(n), NN = N * N;

    auto gemm = [&](bool transpose_left, int m, int cols, int k, const quad *L, int ldl,
                    const quad *Rt, int ldr, quad *out, int ldo) {
        const crtblas_f128_t one{0ull, 0x3FFF000000000000ull}, zero{0ull, 0ull};
        const double t = now_s();
        crtblas_status_t rc = crtblas_qgemm(
            ctx, CRTBLAS_ROW_MAJOR, transpose_left ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            m, cols, k, one, reinterpret_cast<const crtblas_f128_t *>(L), ldl,
            reinterpret_cast<const crtblas_f128_t *>(Rt), ldr, zero,
            reinterpret_cast<crtblas_f128_t *>(out), ldo, nullptr);
        st.gemm_s += now_s() - t;
        ++st.gemm_calls;
        return rc == CRTBLAS_OK;
    };
    auto fp64 = [&](int m, std::vector<double> &a, std::vector<double> &vals) {
        const double t = now_s();
        bool ok = fp64_solver(m, a, vals);
        st.fp64_s += now_s() - t;
        return ok;
    };

    // Scale by a power of two so that the FP64 start cannot overflow or underflow.
    quad amax = 0;
    for (size_t i = 0; i < NN; ++i) {
        if (!is_finite(A[i])) return Status::InvalidInput;
        amax = std::max(amax, magnitude(A[i]));
    }
    if (amax == 0) {
        std::fill(w, w + n, quad(0));
        for (size_t i = 0; i < NN; ++i) Z[i] = (i % (N + 1) == 0) ? 1 : 0;
        if (stats) *stats = st;
        return Status::Ok;
    }
    const int exponent = exponent_of(amax);

    std::vector<quad> As(NN), X(NN), G(NN), Y(NN), S(NN), lam(N);
    std::vector<double> a64(NN), w64;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (size_t p = N * i; p < N * (i + 1); ++p) {
            As[p] = scale(A[p], -exponent);
            a64[p] = static_cast<double>(As[p]);
        }
    }
    if (!fp64(n, a64, w64)) return Status::LapackError;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) X[N * i + j] = a64[N * j + i];
    }

    // Keep As, X, Y, and output scratch resident on the GPU across refinement steps so As is
    // uploaded once, X is uploaded once per step instead of 4x, and Y = As * X never crosses PCIe.
    // If anything fails, because VRAM is tight for example, these buffers are released and the failed
    // operation and all later ones use host-bounced crtblas_qgemm.
    struct DevBuf {
        crtblas_ctx_t *c = nullptr;
        crtblas_buf_t *b = nullptr;
        DevBuf() = default;
        DevBuf(crtblas_ctx_t *ctx_, size_t bytes) : c(ctx_), b(crtblas_buf_alloc(ctx_, bytes)) {}
        void reset() { if (b) { crtblas_buf_free(c, b); b = nullptr; } }
        ~DevBuf() { reset(); }
        DevBuf(const DevBuf &) = delete;
        DevBuf &operator=(const DevBuf &) = delete;
    };
    const size_t mat_bytes = NN * sizeof(quad);
    DevBuf d_As(ctx, mat_bytes), d_X(ctx, mat_bytes), d_Y(ctx, mat_bytes), d_tmp(ctx, mat_bytes);
    bool resident = (d_As.b && d_X.b && d_Y.b && d_tmp.b);
    auto release_resident = [&]() {
        d_As.reset(); d_X.reset(); d_Y.reset(); d_tmp.reset();
        resident = false;
    };
    if (resident) {
        const double t = now_s();
        if (crtblas_buf_upload(ctx, d_As.b, 0, As.data(), mat_bytes) != CRTBLAS_OK) resident = false;
        st.gemm_s += now_s() - t;
    }
    if (!resident) release_resident();

    auto dev_upload = [&](crtblas_buf_t *dst, const quad *src) {
        const double t = now_s();
        crtblas_status_t rc = crtblas_buf_upload(ctx, dst, 0, src, mat_bytes);
        st.gemm_s += now_s() - t;
        return rc == CRTBLAS_OK;
    };
    auto dev_download = [&](const crtblas_buf_t *src, quad *dst) {
        const double t = now_s();
        crtblas_status_t rc = crtblas_buf_download(ctx, src, 0, dst, mat_bytes);
        st.gemm_s += now_s() - t;
        return rc == CRTBLAS_OK;
    };
    auto dev_gemm = [&](bool transpose_left, const crtblas_buf_t *L, const crtblas_buf_t *Rt, crtblas_buf_t *out) {
        const crtblas_f128_t one{0ull, 0x3FFF000000000000ull}, zero{0ull, 0ull};
        const double t = now_s();
        crtblas_status_t rc = crtblas_qgemm_dev(
            ctx, CRTBLAS_ROW_MAJOR, transpose_left ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            n, n, n, one, L, n, Rt, n, zero, out, n, nullptr);
        st.gemm_s += now_s() - t;
        ++st.gemm_calls;
        return rc == CRTBLAS_OK;
    };
    // Couplings below this are FP128 rounding noise.
    const double noise = 2.0 * std::ldexp(1.0, -112) *
                         std::max(std::fabs(w64.front()), std::fabs(w64.back()));

    std::vector<int> parent(N);
    auto root = [&](int x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };

    bool converged = false;
    while (!converged) {
        if (st.steps == kMaxSteps) return Status::NotConverged;
        ++st.steps;
        if (resident) {
            bool ok = dev_upload(d_X.b, X.data()) &&
                      dev_gemm(true, d_X.b, d_X.b, d_tmp.b) && dev_download(d_tmp.b, G.data()) && // G = X'X
                      dev_gemm(false, d_As.b, d_X.b, d_Y.b) &&                                    // Y = As*X (stays on GPU)
                      dev_gemm(true, d_X.b, d_Y.b, d_tmp.b) && dev_download(d_tmp.b, S.data());   // S = X'AX
            if (!ok) release_resident();
        }
        if (!resident) {
            if (!gemm(true, n, n, n, X.data(), n, X.data(), n, G.data(), n) ||  // G = X'X
                !gemm(false, n, n, n, As.data(), n, X.data(), n, Y.data(), n) ||
                !gemm(true, n, n, n, X.data(), n, Y.data(), n, S.data(), n)) {  // S = X'AX
                return Status::GemmError;
            }
        }
        for (size_t i = 0; i < N; ++i) lam[i] = S[i * (N + 1)] / G[i * (N + 1)];

        // Correction E: R/2 restores orthogonality (R = I - X'X) and c/gap removes the coupling c
        // between two eigenvectors. Pairs with a large c/gap are not separated yet: group them.
        std::vector<std::vector<int>> linked(N);
        double rmax = 0.0, emax = 0.0;
#pragma omp parallel for schedule(dynamic, 16) reduction(max : rmax, emax)
        for (int i = 0; i < n; ++i) {
            Y[N * i + i] = (1 - G[N * i + i]) / 2;
            rmax = std::max(rmax, std::fabs(static_cast<double>(2 * Y[N * i + i])));
            for (int j = i + 1; j < n; ++j) {
                const quad half_r = -G[N * i + j] / 2;
                const quad c = (S[N * i + j] + S[N * j + i]) / 2 + (lam[i] + lam[j]) * half_r;
                const quad gap = lam[j] - lam[i];
                const double cd = std::fabs(static_cast<double>(c));
                const double gd = std::fabs(static_cast<double>(gap));
                quad turn = 0;
                if (cd <= kConverged * gd) {
                    if (cd > 0) turn = c / gap;
                } else if (cd > noise) { // else: equal to within rounding, any basis is as good
                    if (cd > kResolved * gd) {
                        linked[i].push_back(j);
                    } else {
                        turn = c / gap;
                    }
                }
                Y[N * i + j] = half_r + turn;
                Y[N * j + i] = half_r - turn;
                rmax = std::max(rmax, std::fabs(static_cast<double>(2 * half_r)));
                emax = std::max(emax, std::fabs(static_cast<double>(turn)));
            }
        }

        std::iota(parent.begin(), parent.end(), 0);
        for (int i = 0; i < n; ++i) {
            for (int j : linked[i]) {
                int ri = root(i), rj = root(j);
                if (ri != rj) parent[ri] = rj;
            }
        }
        std::vector<std::vector<int>> groups(N);
        for (int i = 0; i < n; ++i) groups[root(i)].push_back(i);
        groups.erase(std::remove_if(groups.begin(), groups.end(),
                                    [](const std::vector<int> &g) { return g.size() < 2; }),
                     groups.end());

        // For each group, diagonalize the shifted projection of A in FP64.
        std::vector<std::vector<double>> rotations;
        size_t largest = 0;
        for (const std::vector<int> &g : groups) {
            const size_t m = g.size();
            largest = std::max(largest, m);
            quad shift = 0, tmax = 0;
            for (int i : g) shift += lam[i];
            shift /= static_cast<int>(m);
            std::vector<quad> T(m * m);
            for (size_t p = 0; p < m; ++p) {
                for (size_t q = 0; q < m; ++q) {
                    const size_t ij = N * g[p] + g[q], ji = N * g[q] + g[p];
                    T[m * p + q] = (S[ij] + S[ji]) / 2 - shift * G[ij];
                    tmax = std::max(tmax, magnitude(T[m * p + q]));
                    if (p != q) Y[ij] = -G[ij] / 2; // orthogonality only inside a group
                }
            }
            std::vector<double> t64(m * m), vals;
            for (size_t p = 0; p < m * m; ++p) t64[p] = static_cast<double>(T[p] / tmax);
            if (!fp64(static_cast<int>(m), t64, vals)) return Status::LapackError;
            rotations.push_back(std::move(t64));
        }

        if (resident) {
            bool ok = dev_upload(d_Y.b, Y.data()) &&
                      dev_gemm(false, d_X.b, d_Y.b, d_tmp.b) && dev_download(d_tmp.b, S.data());
            if (!ok) release_resident();
        }
        if (!resident) {
            if (!gemm(false, n, n, n, X.data(), n, Y.data(), n, S.data(), n)) return Status::GemmError;
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (size_t p = N * i; p < N * (i + 1); ++p) X[p] += S[p];
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const std::vector<int> &g = groups[gi];
            const std::vector<double> &v = rotations[gi]; // eigenvector q is v[q * m + p]
            const int m = static_cast<int>(g.size());
            std::vector<quad> XJ(N * m), V(static_cast<size_t>(m) * m), out(N * m, 0);
            for (int p = 0; p < m; ++p) {
                for (int q = 0; q < m; ++q) V[static_cast<size_t>(m) * p + q] = v[static_cast<size_t>(m) * q + p];
            }
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                for (int p = 0; p < m; ++p) XJ[static_cast<size_t>(m) * i + p] = X[N * i + g[p]];
            }
            if (m >= kMinGpuGroup) {
                bool ok = gemm(false, n, m, m, XJ.data(), m, V.data(), m, out.data(), m);
                if (!ok && resident) {
                    release_resident();
                    ok = gemm(false, n, m, m, XJ.data(), m, V.data(), m, out.data(), m);
                }
                if (!ok) return Status::GemmError;
            } else {
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) {
                    for (int p = 0; p < m; ++p) {
                        for (int q = 0; q < m; ++q) {
                            out[static_cast<size_t>(m) * i + q] +=
                                XJ[static_cast<size_t>(m) * i + p] * V[static_cast<size_t>(m) * p + q];
                        }
                    }
                }
            }
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                for (int p = 0; p < m; ++p) X[N * i + g[p]] = out[static_cast<size_t>(m) * i + p];
            }
        }

        converged = groups.empty() && std::max(rmax, emax) < kConverged;
        if (verbose) {
            std::printf("  step %d: orthogonality %.1e, largest correction %.1e, unresolved groups %zu (largest %zu)\n",
                        st.steps, rmax, emax, groups.size(), largest);
        }
    }

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return lam[i] < lam[j]; });
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        w[i] = scale(lam[order[i]], exponent);
        for (int j = 0; j < n; ++j) Z[N * i + j] = X[N * i + order[j]];
    }
    st.total_s = now_s() - t_start;
    if (stats) *stats = st;
    return Status::Ok;
}

} // namespace fp128_eigen

#endif // CRTBLAS_EXAMPLE_FP128_EIGEN_HPP
