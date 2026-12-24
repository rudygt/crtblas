// Demo, benchmark and tests for the FP128 symmetric eigensolver in fp128_eigen.hpp.
//
//   fp128_eigen [--device D] tunnel [g] [N]   tunnel splitting that FP64 cannot see
//   fp128_eigen [--device D] bench [N ...]    timing on matrices with known eigenvalues
//   fp128_eigen [--device D] check            tests (used by `make check`)
//
// Every result is checked with CPU __float128 arithmetic that does not go through crtblas.

#include "fp128_eigen.hpp"

#include <quadmath.h>

#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>

using fp128_eigen::quad;
using fp128_eigen::Stats;
using fp128_eigen::Status;

typedef std::vector<quad> Vec;

static const char *status_name(Status s) {
    switch (s) {
    case Status::Ok: return "ok";
    case Status::InvalidInput: return "invalid input";
    case Status::LapackError: return "LAPACK error";
    case Status::GemmError: return "crtblas_qgemm failed (matrix too large for this device?)";
    case Status::NotConverged: return "not converged";
    }
    return "?";
}

static std::string str(quad x, const char *fmt = "%.12Qe") {
    char buf[128];
    quadmath_snprintf(buf, sizeof(buf), fmt, x);
    return buf;
}

static std::vector<double> fp64_eigenvalues(int n, const Vec &A) {
    std::vector<double> a(A.size()), w;
    for (size_t i = 0; i < A.size(); ++i) a[i] = static_cast<double>(A[i]);
    if (!fp128_eigen::eigh_fp64(n, a, w)) std::fprintf(stderr, "dsyevd failed\n");
    return w;
}

// Dense A = U diag(lam) U' with U a cosine transform (DCT-II) with shuffled, sign-flipped rows.
// Test sizes use a plain CPU product. Large benchmark matrices would take minutes, so they use crtblas.
static bool matrix_with_eigenvalues(crtblas_ctx_t *ctx, const Vec &lam, Vec &A) {
    const int n = static_cast<int>(lam.size());
    const size_t N = lam.size();
    Vec cosines(4 * N), U(N * N), UL(N * N);
    for (int i = 0; i < 4 * n; ++i) cosines[i] = cosq(M_PIq * i / (2 * n));
    const quad s0 = sqrtq(quad(1) / n), s = sqrtq(quad(2) / n);
    std::mt19937 rng(11);
    std::vector<int> row(N), sign(N);
    std::iota(row.begin(), row.end(), 0);
    std::shuffle(row.begin(), row.end(), rng);
    for (int &v : sign) v = (rng() & 1u) ? 1 : -1;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            U[N * i + k] = sign[i] * (k ? s : s0) * cosines[(2 * static_cast<size_t>(row[i]) + 1) * k % (4 * N)];
            UL[N * i + k] = U[N * i + k] * lam[k];
        }
    }
    A.assign(N * N, 0);
    if (n <= 256) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) A[N * i + j] += UL[N * i + k] * U[N * j + k];
            }
        }
    } else {
        const crtblas_f128_t one{0ull, 0x3FFF000000000000ull}, zero{0ull, 0ull};
        if (crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_TRANS, n, n, n, one,
                          reinterpret_cast<const crtblas_f128_t *>(UL.data()), n,
                          reinterpret_cast<const crtblas_f128_t *>(U.data()), n, zero,
                          reinterpret_cast<crtblas_f128_t *>(A.data()), n, nullptr) != CRTBLAS_OK) {
            return false;
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) A[N * i + j] = A[N * j + i] = (A[N * i + j] + A[N * j + i]) / 2;
    }
    return true;
}

// Compensated (Neumaier) sum, so that the checks do not add rounding error of their own.
struct Sum {
    quad sum = 0, lost = 0;
    void add(quad x) {
        const quad t = sum + x;
        lost += fabsq(sum) >= fabsq(x) ? (sum - t) + x : (x - t) + sum;
        sum = t;
    }
    quad value() const { return sum + lost; }
};

struct Quality {
    double residual = 0.0;      // max |A z - w z| / max |w|
    double orthogonality = 0.0; // max |Z'Z - I|
};

// Checks `samples` eigenvectors, each one against all the others.
static Quality check_vectors(int n, const Vec &A, const Vec &w, const Vec &Z, int samples) {
    const size_t N = static_cast<size_t>(n);
    const quad scale = fmaxq(fabsq(w.front()), fabsq(w.back()));
    double res = 0.0, orth = 0.0;
    samples = std::min(samples, n);
#pragma omp parallel for schedule(dynamic, 1) reduction(max : res, orth)
    for (int s = 0; s < samples; ++s) {
        const int j = samples == 1 ? 0 : static_cast<int>(static_cast<int64_t>(s) * (n - 1) / (samples - 1));
        Vec z(N);
        std::vector<Sum> dots(N);
        for (int i = 0; i < n; ++i) z[i] = Z[N * i + j];
        for (int i = 0; i < n; ++i) {
            Sum r;
            r.add(-w[j] * z[i]);
            for (int k = 0; k < n; ++k) {
                r.add(A[N * i + k] * z[k]);
                dots[k].add(z[i] * Z[N * i + k]);
            }
            if (scale > 0) res = std::max(res, static_cast<double>(fabsq(r.value()) / scale));
        }
        for (int k = 0; k < n; ++k) orth = std::max(orth, static_cast<double>(fabsq(dots[k].value() - (k == j))));
    }
    Quality q;
    q.residual = res;
    q.orthogonality = orth;
    return q;
}

// Double well H = p^2/2 + x^2 (1 - sqrt(g) x)^2 / 2 in a dense sinc-DVR basis (Colbert and Miller 1992).
static Vec double_well(int n, quad g) {
    const quad lo = -11, hi = 1 / sqrtq(g) + 11, h = (hi - lo) / (n - 1);
    const size_t N = static_cast<size_t>(n);
    Vec H(N * N);
    for (int i = 0; i < n; ++i) {
        const quad x = lo + h * i, v = x * (1 - sqrtq(g) * x);
        for (int j = 0; j < n; ++j) {
            const quad d = i - j;
            H[N * i + j] = i == j ? M_PIq * M_PIq / (6 * h * h) + v * v / 2
                                  : (((i - j) & 1) ? -1 : 1) / (h * h * d * d);
        }
    }
    return H;
}

// Splitting of the two lowest levels from the one-instanton expansion through g^8
// (Zinn-Justin and Jentschura, "Multi-instantons and exact results II", eq. 8.13a, quant-ph/0501137).
static quad instanton_splitting(quad g) {
    static const quad c[] = {71 / 12.0Q,
                             6299 / 288.0Q,
                             2691107 / 10368.0Q,
                             2125346615 / 497664.0Q,
                             509978166739 / 5971968.0Q,
                             846134074443319 / 429981696.0Q,
                             262352915454007369 / 5159780352.0Q,
                             717976540715437267525.0Q / 495338913792.0Q};
    quad series = 1, power = 1;
    for (quad ck : c) series -= ck * (power *= g);
    return 2 * expq(-1 / (6 * g)) / sqrtq(M_PIq * g) * series;
}

static int run_tunnel(crtblas_ctx_t *ctx, double g, int n) {
    const Vec H = double_well(n, g);
    Vec w(n), Z(H.size());
    Stats st;
    const Status rc = fp128_eigen::eigh(ctx, n, H.data(), w.data(), Z.data(), &st, true);
    if (rc != Status::Ok) {
        std::printf("FAIL: %s\n", status_name(rc));
        return 1;
    }
    const std::vector<double> w64 = fp64_eigenvalues(n, H);
    const quad split = w[1] - w[0], theory = instanton_splitting(g);
    std::printf("Double well, g = %g, dense %d x %d Hamiltonian\n", g, n, n);
    std::printf("  E0 (FP128)            %s\n", str(w[0], "%.30Qf").c_str());
    std::printf("  E1 (FP128)            %s\n", str(w[1], "%.30Qf").c_str());
    std::printf("  E1 - E0, FP128        %s\n", str(split).c_str());
    std::printf("  E1 - E0, theory       %s  (relative difference %.1e)\n", str(theory).c_str(),
                std::fabs(static_cast<double>(split / theory - 1)));
    std::printf("  E1 - E0, FP64 LAPACK  %.12e\n", w64[1] - w64[0]);
    std::printf("  %.3f s: FP64 LAPACK %.3f s, crtblas_qgemm %.3f s (%d calls), other CPU work %.3f s\n",
                st.total_s, st.fp64_s, st.gemm_s, st.gemm_calls, st.total_s - st.fp64_s - st.gemm_s);
    return 0;
}

static Vec uniform_spectrum(int n) {
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Vec lam(n);
    for (quad &x : lam) x = quad(u(rng)) + quad(u(rng)) * 0x1p-60;
    std::sort(lam.begin(), lam.end());
    return lam;
}

// Evenly spaced on a log scale from 10^-decades to 1.
static Vec graded_spectrum(int n, int decades) {
    Vec lam(n);
    for (int i = 0; i < n; ++i) lam[i] = powq(10, -quad(decades) * (n - 1 - i) / (n - 1));
    return lam;
}

static int run_bench(crtblas_ctx_t *ctx, const std::vector<int> &sizes) {
    const int kRuns = 3;
    std::printf("%-28s %6s | %8s %8s %8s %8s | %5s | %9s %9s | %8s %8s\n", "eigenvalues", "N", "total s",
                "FP64 s", "QGEMM s", "other s", "steps", "err FP64", "err FP128", "residual", "orthog.");
    for (int n : sizes) {
        for (int kind = 0; kind < 2; ++kind) {
            const Vec lam = kind ? graded_spectrum(n, 25) : uniform_spectrum(n);
            Vec A, w(n), Z;
            if (!matrix_with_eigenvalues(ctx, lam, A)) {
                std::printf("N = %d: too large for this device\n", n);
                return 1;
            }
            Z.resize(A.size());
            std::vector<Stats> runs(kRuns);
            for (Stats &st : runs) {
                const Status rc = fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data(), &st);
                if (rc != Status::Ok) {
                    std::printf("N = %d: %s\n", n, status_name(rc));
                    return 1;
                }
            }
            std::sort(runs.begin(), runs.end(), [](const Stats &a, const Stats &b) { return a.total_s < b.total_s; });
            const Stats &st = runs[kRuns / 2];
            const std::vector<double> w64 = fp64_eigenvalues(n, A);
            double e64 = 0.0, e128 = 0.0;
            for (int i = 0; i < n; ++i) {
                e64 = std::max(e64, static_cast<double>(fabsq(w64[i] - lam[i])));
                e128 = std::max(e128, static_cast<double>(fabsq(w[i] - lam[i])));
            }
            const Quality q = check_vectors(n, A, w, Z, 16);
            std::printf("%-28s %6d | %8.3f %8.3f %8.3f %8.3f | %5d | %9.1e %9.1e | %8.1e %8.1e\n",
                        kind ? "10^-25 to 1, log-spaced" : "random in [-1, 1]", n, st.total_s, st.fp64_s,
                        st.gemm_s, st.total_s - st.fp64_s - st.gemm_s, st.steps, e64, e128, q.residual,
                        q.orthogonality);
        }
    }
    return 0;
}

static int run_check(crtblas_ctx_t *ctx) {
    int failures = 0;
    const double kTol = 2e-33;

    // `scale` only multiplies the matrix, so errors are relative to the largest eigenvalue.
    auto known = [&](const char *name, Vec lam, quad scale) {
        std::sort(lam.begin(), lam.end());
        const int n = static_cast<int>(lam.size());
        Vec A;
        matrix_with_eigenvalues(ctx, lam, A);
        for (quad &x : A) x *= scale;
        Vec w(n), Z(A.size());
        Stats st;
        const Status rc = fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data(), &st);
        double err = 0.0;
        Quality q;
        if (rc == Status::Ok) {
            const quad top = fmaxq(fabsq(lam.front()), fabsq(lam.back()));
            for (int i = 0; i < n; ++i) err = std::max(err, static_cast<double>(fabsq(w[i] / scale - lam[i]) / top));
            q = check_vectors(n, A, w, Z, n);
        }
        const bool ok = rc == Status::Ok && err < kTol && q.residual < kTol && q.orthogonality < kTol;
        std::printf("%s %-34s N=%-4d steps=%-2d eigenvalues %.1e  residual %.1e  orthogonality %.1e%s%s\n",
                    ok ? "PASS" : "FAIL", name, n, st.steps, err, q.residual, q.orthogonality,
                    rc == Status::Ok ? "" : "  ", rc == Status::Ok ? "" : status_name(rc));
        failures += !ok;
    };

    known("1 x 1", Vec{-3}, 1);
    known("2 x 2", Vec{1, 1 + scalbnq(1, -90)}, 1);
    known("random spectrum", uniform_spectrum(131), 1);
    known("random spectrum, scaled by 1e+4000", uniform_spectrum(64), 1e4000Q);
    known("random spectrum, scaled by 1e-4000", uniform_spectrum(64), 1e-4000Q);
    known("log-spaced, 10^-12 to 1", graded_spectrum(128, 12), 1);
    known("log-spaced, 10^-25 to 1", graded_spectrum(128, 25), 1);
    known("identity", Vec(48, 1), 1);
    {
        Vec lam;
        for (int i = 0; i < 120; ++i) lam.push_back(1 + i / 40);
        known("three eigenvalues, 40 times each", lam, 1);
        lam.clear();
        for (int i = 0; i < 60; ++i) {
            lam.push_back(quad(i - 30) / 7);
            lam.push_back(quad(i - 30) / 7 + 1e-20Q * (i + 1));
        }
        known("60 pairs, gaps from 1e-20", lam, 1);
        lam.clear();
        for (int i = 0; i < 100; ++i) lam.push_back(1 + i * 1e-18Q);
        known("100 eigenvalues within 1e-16", lam, 1);
    }

    { // Zero, diagonal and invalid matrices.
        const int n = 5;
        Vec A(n * n, 0), w(n), Z(n * n);
        bool ok = fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data()) == Status::Ok;
        for (int i = 0; i < n; ++i) ok = ok && w[i] == 0 && Z[i * n + i] == 1;
        for (int i = 0; i < n; ++i) A[i * n + i] = n - i;
        ok = ok && fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data()) == Status::Ok;
        for (int i = 0; i < n; ++i) ok = ok && w[i] == i + 1;
        A[1] = A[n] = nanq("");
        ok = ok && fp128_eigen::eigh(ctx, n, A.data(), w.data(), Z.data()) == Status::InvalidInput;
        std::printf("%s zero, diagonal and NaN matrices\n", ok ? "PASS" : "FAIL");
        failures += !ok;
    }

    { // Physics test: the reference does not come from a matrix computation at all.
        const quad g = 0.003Q;
        const int n = 384;
        const Vec H = double_well(n, g);
        Vec w(n), Z(H.size());
        const Status rc = fp128_eigen::eigh(ctx, n, H.data(), w.data(), Z.data());
        const quad split = w[1] - w[0], theory = instanton_splitting(g);
        const double diff = rc == Status::Ok ? std::fabs(static_cast<double>(split / theory - 1)) : 1.0;
        const bool ok = diff < 1e-9;
        std::printf("%s tunnel splitting %s, theory %s (relative difference %.1e)\n", ok ? "PASS" : "FAIL",
                    str(split, "%.8Qe").c_str(), str(theory, "%.8Qe").c_str(), diff);
        failures += !ok;
    }

    std::printf(failures ? "%d EIGENSOLVER CHECK(S) FAILED\n" : "ALL EIGENSOLVER CHECKS PASS\n", failures);
    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    std::string device;
    if (args.size() >= 2 && args[0] == "--device") {
        device = args[1];
        args.erase(args.begin(), args.begin() + 2);
    }
    const std::string mode = args.empty() ? "tunnel" : args[0];
    if (mode != "tunnel" && mode != "bench" && mode != "check") {
        std::fprintf(stderr, "Usage: %s [--device D] tunnel [g] [N] | bench [N ...] | check\n", argv[0]);
        return 2;
    }
    crtblas_ctx_t *ctx = crtblas_create(device.empty() ? nullptr : device.c_str());
    if (!ctx) {
        std::fprintf(stderr, "No usable Vulkan device\n");
        return 1;
    }
    crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    std::printf("Device: %s\n", crtblas_device_info(ctx)->name);

    int rc = 0;
    if (mode == "check") {
        rc = run_check(ctx);
    } else if (mode == "bench") {
        std::vector<int> sizes;
        for (size_t i = 1; i < args.size(); ++i) sizes.push_back(std::atoi(args[i].c_str()));
        if (sizes.empty()) sizes = {1024, 2048};
        for (int n : sizes) {
            if (n < 2) {
                std::fprintf(stderr, "N must be at least 2\n");
                crtblas_destroy(ctx);
                return 2;
            }
        }
        rc = run_bench(ctx, sizes);
    } else {
        const double g = args.size() > 1 ? std::atof(args[1].c_str()) : 0.003;
        const int n = args.size() > 2 ? std::atoi(args[2].c_str()) : 1024;
        if (!(g > 0.0) || n < 2) {
            std::fprintf(stderr, "g must be positive and N at least 2\n");
            crtblas_destroy(ctx);
            return 2;
        }
        rc = run_tunnel(ctx, g, n);
    }
    crtblas_destroy(ctx);
    return rc;
}
