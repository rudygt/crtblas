// Tests every DGEMM name exported by the LD_PRELOAD shim, independently of any installed BLAS.
//
// Built twice: with -DFAKE_BLAS as a library that exports the same names and records its calls,
// and as a program linked against that library. Run the program with the shim preloaded and
// CRTBLAS_MIN_OPS=100000. For each name it checks that
//  - large products are computed by crtblas, correctly, without reaching the library
//  - a small product reaches the library's function of the same name with its arguments intact
//  - neither leaves floating-point exception flags set, which NumPy would report as a warning
// It also checks that a process that made only small calls can still offload after a fork, and with
// floating-point traps enabled. With --no-calls it does nothing, to test the shim's notice at exit.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fenv.h>
#include <random>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define FOR_EACH_DGEMM(FORTRAN, CBLAS)                                      \
    FORTRAN(dgemm_, int) CBLAS(cblas_dgemm, int)                            \
    FORTRAN(dgemm_64_, int64_t) CBLAS(cblas_dgemm64_, int64_t)              \
    FORTRAN(scipy_dgemm_, int) CBLAS(scipy_cblas_dgemm, int)                \
    FORTRAN(scipy_dgemm_64_, int64_t) CBLAS(scipy_cblas_dgemm64_, int64_t)

struct Call {
    char name[32];
    int count, layout, ta, tb;
    int64_t m, n, k, lda, ldb, ldc;
    double alpha, beta;
    const double *a, *b;
    double *c;
};

#ifdef FAKE_BLAS

extern "C" {
Call last_call;

#define FORTRAN(fn, Int)                                                                               \
    void fn(const char *ta, const char *tb, const Int *m, const Int *n, const Int *k,                  \
            const double *alpha, const double *a, const Int *lda, const double *b, const Int *ldb,     \
            const double *beta, double *c, const Int *ldc, size_t, size_t) {                           \
        last_call = Call{#fn, last_call.count + 1, 102, *ta, *tb, *m, *n, *k, *lda, *ldb, *ldc,        \
                         *alpha, *beta, a, b, c};                                                      \
    }
#define CBLAS(fn, Int)                                                                                 \
    void fn(int layout, int ta, int tb, Int m, Int n, Int k, double alpha, const double *a, Int lda,   \
            const double *b, Int ldb, double beta, double *c, Int ldc) {                               \
        last_call = Call{#fn, last_call.count + 1, layout, ta, tb, m, n, k, lda, ldb, ldc,             \
                         alpha, beta, a, b, c};                                                        \
    }
FOR_EACH_DGEMM(FORTRAN, CBLAS)
}

#else

extern "C" {
extern Call last_call;
#define FORTRAN(fn, Int)                                                                               \
    void fn(const char *, const char *, const Int *, const Int *, const Int *, const double *,         \
            const double *, const Int *, const double *, const Int *, const double *, double *,        \
            const Int *, size_t, size_t);
#define CBLAS(fn, Int)                                                                                 \
    void fn(int, int, int, Int, Int, Int, double, const double *, Int, const double *, Int, double,    \
            double *, Int);
FOR_EACH_DGEMM(FORTRAN, CBLAS)
#undef FORTRAN
#undef CBLAS
}

static int failures = 0;

static void report(const char *name, bool large_ok, bool small_ok) {
    const bool flags_ok = fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW) == 0;
    const bool ok = large_ok && small_ok && flags_ok;
    std::printf("%s %-22s large products on crtblas: %s, small product passed through: %s, FP flags: %s\n",
                ok ? "PASS" : "FAIL", name, large_ok ? "ok" : "WRONG", small_ok ? "ok" : "WRONG",
                flags_ok ? "clean" : "SET");
    failures += !ok;
    feclearexcept(FE_ALL_EXCEPT);
}

// C = 2 op(A) op(B) - 0.5 C in column-major order, all with padded leading dimensions.
struct Problem {
    int m, n, k;
    int64_t lda, ldb, ldc = m + 3;
    std::vector<double> a, b, c, expected;

    Problem(bool ta, bool tb) : Problem(ta, tb, 96, 80, 112, 115, 117) {}

    // With k = 1 and no transposition of A, only the first column of A is used, so that lda can be
    // too large for 32 bits. The same holds for a transposed B.
    static Problem huge_ld(int64_t ld) { return Problem(false, true, 330, 310, 1, ld, ld + 1); }

    bool correct() const {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < ldc; ++i) {
                const double got = c[i + j * ldc], want = expected[i + j * ldc];
                if (i < m ? !(std::fabs(got - want) <= 1e-13 * std::fabs(want)) : got != want) return false;
            }
        }
        return true;
    }

  private:
    Problem(bool ta, bool tb, int m, int n, int k, int64_t lda, int64_t ldb)
        : m(m), n(n), k(k), lda(lda), ldb(ldb), a(120 * 120), b(120 * 120), c(ldc * n) {
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> u(0.5, 2.0);
        for (double &x : a) x = u(rng);
        for (double &x : b) x = u(rng);
        for (double &x : c) x = u(rng);
        expected = c;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double sum = 0.0;
                for (int p = 0; p < k; ++p) sum += a[ta ? p + i * lda : i + p * lda] * b[tb ? j + p * ldb : p + j * ldb];
                expected[i + j * ldc] = 2.0 * sum - 0.5 * c[i + j * ldc];
            }
        }
    }
};

static bool passed_through(const char *name, int count, int layout, int ta, int tb, int64_t big,
                           const Problem &p) {
    const Call &l = last_call;
    return std::strcmp(l.name, name) == 0 && l.count == count + 1 && l.layout == layout && l.ta == ta &&
           l.tb == tb && l.m == 2 && l.n == 3 && l.k == 4 && l.lda == big && l.ldb == big + 1 &&
           l.ldc == big + 2 && l.alpha == 2.0 && l.beta == -0.5 && l.a == p.a.data() &&
           l.b == p.b.data() && l.c == p.c.data();
}

// A leading dimension that only fits in 64 bits shows whether ILP64 arguments are truncated.
template <typename Int> static Int big_ld() { return sizeof(Int) == 8 ? static_cast<Int>((int64_t(1) << 33) + 7) : 400; }

static const double alpha = 2.0, beta = -0.5;

// Fortran integers sit next to nonzero neighbors, so reading them with the wrong width fails.
template <typename Int, typename Fn> static bool fortran_offloads(Fn fn, const char *ta, const char *tb, Problem p) {
    const Int v[] = {static_cast<Int>(p.m),   static_cast<Int>(p.n),   static_cast<Int>(p.k), static_cast<Int>(p.lda),
                     static_cast<Int>(p.ldb), static_cast<Int>(p.ldc), -1};
    const int before = last_call.count;
    fn(ta, tb, &v[0], &v[1], &v[2], &alpha, p.a.data(), &v[3], p.b.data(), &v[4], &beta, p.c.data(), &v[5], 1, 1);
    return last_call.count == before && p.correct();
}

template <typename Int, typename Fn> static bool cblas_offloads(Fn fn, int ta, int tb, Problem p) {
    const int before = last_call.count;
    fn(102, ta, tb, p.m, p.n, p.k, alpha, p.a.data(), static_cast<Int>(p.lda), p.b.data(), static_cast<Int>(p.ldb),
       beta, p.c.data(), static_cast<Int>(p.ldc));
    return last_call.count == before && p.correct();
}

// Must run before this process makes a large call.
static void test_fork() {
    double x[4] = {1, 2, 3, 4}, y[4] = {};
    cblas_dgemm(102, 111, 111, 2, 2, 2, 1.0, x, 2, x, 2, 0.0, y, 2);
    const pid_t child = fork();
    if (child == 0) {
        feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
        _exit(cblas_offloads<int>(cblas_dgemm, 112, 111, Problem(true, false)) ? 0 : 1);
    }
    int status = -1;
    const bool ok = child > 0 && waitpid(child, &status, 0) == child && status == 0;
    std::printf("%s offload in a forked child, with floating-point traps\n", ok ? "PASS" : "FAIL");
    failures += !ok;
}

int main(int argc, char **) {
    if (argc > 1) return 0;
    test_fork();
    feclearexcept(FE_ALL_EXCEPT);
#define FORTRAN(fn, Int)                                                                               \
    {                                                                                                  \
        const Int big = big_ld<Int>();                                                                 \
        const bool large = fortran_offloads<Int>(fn, "T", "N", Problem(true, false)) &&                \
                           fortran_offloads<Int>(fn, "c", "C", Problem(true, true)) &&                 \
                           fortran_offloads<Int>(fn, "n", "t", Problem::huge_ld(big));                 \
        Problem p(true, false);                                                                        \
        const int before = last_call.count;                                                            \
        const Int w[] = {2, 3, 4, big, static_cast<Int>(big + 1), static_cast<Int>(big + 2), -1};      \
        fn("T", "N", &w[0], &w[1], &w[2], &alpha, p.a.data(), &w[3], p.b.data(), &w[4], &beta,         \
           p.c.data(), &w[5], 1, 1);                                                                   \
        report(#fn, large, passed_through(#fn, before, 102, 'T', 'N', big, p));                        \
    }
#define CBLAS(fn, Int)                                                                                 \
    {                                                                                                  \
        const Int big = big_ld<Int>();                                                                 \
        const bool large = cblas_offloads<Int>(fn, 112, 111, Problem(true, false)) &&                  \
                           cblas_offloads<Int>(fn, 113, 113, Problem(true, true)) &&                   \
                           cblas_offloads<Int>(fn, 111, 112, Problem::huge_ld(big));                   \
        Problem p(true, false);                                                                        \
        const int before = last_call.count;                                                            \
        fn(102, 112, 111, 2, 3, 4, alpha, p.a.data(), big, p.b.data(), big + 1, beta, p.c.data(),      \
           big + 2);                                                                                   \
        report(#fn, large, passed_through(#fn, before, 102, 112, 111, big, p));                        \
    }
    FOR_EACH_DGEMM(FORTRAN, CBLAS)
    std::printf(failures ? "%d SHIM SYMBOL TEST(S) FAILED\n" : "ALL SHIM SYMBOL TESTS PASS\n", failures);
    return failures ? 1 : 0;
}

#endif
