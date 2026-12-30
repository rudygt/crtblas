// Tests every DGEMM, DSYRK, ZGEMM and DPOTRF name exported by the LD_PRELOAD shim, and the functions of the FlexiBLAS
// hook, independently of any installed BLAS.
//
// Built twice: with -DFAKE_BLAS as a library that exports the same names and records its calls,
// and as a program linked against that library. Run the program with the shim preloaded and
// CRTBLAS_MIN_OPS=100000 and CRTBLAS_MIN_CHOLESKY=250. For each name it checks that
//  - large products are computed by crtblas, correctly, without reaching the library
//  - a small product reaches the library's function of the same name with its arguments intact
//  - neither leaves floating-point exception flags set, which NumPy would report as a warning
// It also checks that a process that made only small calls can still offload after a fork, and with
// floating-point traps enabled. With --no-calls it does nothing, to test the shim's notice at exit.
// With --refused it makes 20 large calls that "accurate" must refuse, to test how the shim reacts.
//
// With --hook <plugin>, or --hook64 for 64-bit integers, it makes the same checks for hook_dgemm,
// hook_dsyrk and hook_zgemm of a FlexiBLAS plugin. The library then stands in for the FlexiBLAS backend.

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fenv.h>
#include <random>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using Z = std::complex<double>;

#define FOR_EACH_GEMM(FORTRAN, CBLAS)                                                    \
    FORTRAN(dgemm_, int, double) CBLAS(cblas_dgemm, int, double)                         \
    FORTRAN(dgemm_64_, int64_t, double) CBLAS(cblas_dgemm64_, int64_t, double)           \
    FORTRAN(scipy_dgemm_, int, double) CBLAS(scipy_cblas_dgemm, int, double)             \
    FORTRAN(scipy_dgemm_64_, int64_t, double) CBLAS(scipy_cblas_dgemm64_, int64_t, double) \
    FORTRAN(zgemm_, int, Z) CBLAS(cblas_zgemm, int, Z)                                   \
    FORTRAN(zgemm_64_, int64_t, Z) CBLAS(cblas_zgemm64_, int64_t, Z)                     \
    FORTRAN(scipy_zgemm_, int, Z) CBLAS(scipy_cblas_zgemm, int, Z)                       \
    FORTRAN(scipy_zgemm_64_, int64_t, Z) CBLAS(scipy_cblas_zgemm64_, int64_t, Z)

#define FOR_EACH_SYRK(FORTRAN, CBLAS)                               \
    FORTRAN(dsyrk_, int) CBLAS(cblas_dsyrk, int)                    \
    FORTRAN(dsyrk_64_, int64_t) CBLAS(cblas_dsyrk64_, int64_t)      \
    FORTRAN(scipy_dsyrk_, int) CBLAS(scipy_cblas_dsyrk, int)        \
    FORTRAN(scipy_dsyrk_64_, int64_t) CBLAS(scipy_cblas_dsyrk64_, int64_t)

#define FOR_EACH_POTRF(FORTRAN)              \
    FORTRAN(dpotrf_, dtrtri_, int)           \
    FORTRAN(dpotrf_64_, dtrtri_64_, int64_t) \
    FORTRAN(scipy_dpotrf_, scipy_dtrtri_, int) FORTRAN(scipy_dpotrf_64_, scipy_dtrtri_64_, int64_t)

// CBLAS takes alpha and beta by value for DGEMM and by address for ZGEMM.
template <typename T> struct Scalar;
template <> struct Scalar<double> {
    using Arg = double;
    static double pass(const double &x) { return x; }
    static Z value(double x) { return x; }
};
template <> struct Scalar<Z> {
    using Arg = const Z *;
    static const Z *pass(const Z &x) { return &x; }
    static Z value(const Z *x) { return *x; }
};

// For DSYRK, ta is uplo, tb is trans, m is n, and b and ldb are not used. For DPOTRF, only ta, n, a and lda are used.
struct Call {
    char name[32];
    int count, layout, ta, tb;
    int64_t m, n, k, lda, ldb, ldc;
    Z alpha, beta;
    const void *a, *b, *c;
};

#ifdef FAKE_BLAS

extern "C" {
Call last_call;
bool hook_ilp64; // integer size of the chain functions, which have the same names for both sizes
}

template <typename Int, typename T>
static void record_fortran(const char *name, const char *ta, const char *tb, const void *m, const void *n,
                           const void *k, const T *alpha, const void *a, const void *lda, const void *b,
                           const void *ldb, const T *beta, const void *c, const void *ldc) {
    auto i = [](const void *p) -> int64_t { return *static_cast<const Int *>(p); };
    last_call = Call{{}, last_call.count + 1, 102, *ta, *tb, i(m), i(n), i(k), i(lda), i(ldb), i(ldc),
                     *alpha, *beta, a, b, c};
    std::strcpy(last_call.name, name);
}

extern "C" {
#define FORTRAN(fn, Int, T)                                                                            \
    void fn(const char *ta, const char *tb, const Int *m, const Int *n, const Int *k, const T *alpha,  \
            const T *a, const Int *lda, const T *b, const Int *ldb, const T *beta, T *c,               \
            const Int *ldc, size_t, size_t) {                                                          \
        record_fortran<Int>(#fn, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                \
    }
#define CBLAS(fn, Int, T)                                                                              \
    void fn(int layout, int ta, int tb, Int m, Int n, Int k, Scalar<T>::Arg alpha, const T *a,         \
            Int lda, const T *b, Int ldb, Scalar<T>::Arg beta, T *c, Int ldc) {                        \
        last_call = Call{#fn, last_call.count + 1, layout, ta, tb, m, n, k, lda, ldb, ldc,             \
                         Scalar<T>::value(alpha), Scalar<T>::value(beta), a, b, c};                    \
    }
FOR_EACH_GEMM(FORTRAN, CBLAS)

#define SYRK_FORTRAN(fn, Int)                                                                          \
    void fn(const char *uplo, const char *trans, const Int *n, const Int *k, const double *alpha,      \
            const double *a, const Int *lda, const double *beta, double *c, const Int *ldc, size_t, size_t) { \
        record_fortran<Int>(#fn, uplo, trans, n, n, k, alpha, a, lda, nullptr, lda, beta, c, ldc);     \
    }
#define SYRK_CBLAS(fn, Int)                                                                            \
    void fn(int layout, int uplo, int trans, Int n, Int k, double alpha, const double *a, Int lda,     \
            double beta, double *c, Int ldc) {                                                         \
        last_call = Call{#fn, last_call.count + 1, layout, uplo, trans, n, n, k, lda, lda, ldc,        \
                         alpha, beta, a, nullptr, c};                                                  \
    }
FOR_EACH_SYRK(SYRK_FORTRAN, SYRK_CBLAS)

// Factor or invert the lower triangle of A, seen as rows if uplo is 'U'.
static int potrf(char uplo, int64_t n, double *a, int64_t lda) {
    auto l = [&](int64_t i, int64_t j) -> double & { return uplo == 'U' ? a[i * lda + j] : a[j * lda + i]; };
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = j; i < n; ++i) {
            double sum = l(i, j);
            for (int64_t k = 0; k < j; ++k) sum -= l(i, k) * l(j, k);
            if (i == j && !(sum > 0)) return static_cast<int>(j + 1);
            l(i, j) = i == j ? std::sqrt(sum) : sum / l(j, j);
        }
    }
    return 0;
}
static int trtri(char uplo, int64_t n, double *a, int64_t lda) {
    auto l = [&](int64_t i, int64_t j) -> double & { return uplo == 'U' ? a[i * lda + j] : a[j * lda + i]; };
    for (int64_t j = n; j-- > 0;) { // the columns after j are already inverted
        const double d = 1 / l(j, j);
        for (int64_t i = n; --i > j;) {
            double sum = 0;
            for (int64_t k = j + 1; k <= i; ++k) sum += l(i, k) * l(k, j);
            l(i, j) = -sum * d;
        }
        l(j, j) = d;
    }
    return 0;
}
#define POTRF(fn, inverse, Int)                                                                        \
    void fn(const char *uplo, const Int *n, double *a, const Int *lda, Int *info, size_t) {            \
        last_call = Call{#fn, last_call.count + 1, 102, *uplo, 0, 0, *n, 0, *lda, 0, 0, 0.0, 0.0, a, nullptr, nullptr}; \
        *info = *n < 250 || *n == 256 ? potrf(*uplo, *n < 3 ? 0 : *n, a, *lda) : -99;                  \
    }                                                                                                  \
    void inverse(const char *uplo, const char *, const Int *n, double *a, const Int *lda, Int *info, size_t, size_t) { \
        *info = trtri(*uplo, *n, a, *lda);                                                             \
    }
FOR_EACH_POTRF(POTRF)

void flexiblas_chain_dsyrk_(const char *uplo, const char *trans, const void *n, const void *k, const double *alpha,
                            const double *a, const void *lda, const double *beta, double *c, const void *ldc,
                            size_t, size_t) {
    (hook_ilp64 ? record_fortran<int64_t, double> : record_fortran<int, double>)(
        "flexiblas_chain_dsyrk_", uplo, trans, n, n, k, alpha, a, lda, nullptr, lda, beta, c, ldc);
}

#define CHAIN(fn, T)                                                                                   \
    void fn(const char *ta, const char *tb, const void *m, const void *n, const void *k,               \
            const T *alpha, const T *a, const void *lda, const T *b, const void *ldb, const T *beta,   \
            T *c, const void *ldc, size_t, size_t) {                                                   \
        (hook_ilp64 ? record_fortran<int64_t, T> : record_fortran<int, T>)(                            \
            #fn, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                \
    }
CHAIN(flexiblas_chain_dgemm_, double)
CHAIN(flexiblas_chain_zgemm_, Z)
}

#else

extern "C" {
extern Call last_call;
extern bool hook_ilp64;
#define FORTRAN(fn, Int, T)                                                                            \
    void fn(const char *, const char *, const Int *, const Int *, const Int *, const T *, const T *,   \
            const Int *, const T *, const Int *, const T *, T *, const Int *, size_t, size_t);
#define CBLAS(fn, Int, T)                                                                              \
    void fn(int, int, int, Int, Int, Int, Scalar<T>::Arg, const T *, Int, const T *, Int,              \
            Scalar<T>::Arg, T *, Int);
FOR_EACH_GEMM(FORTRAN, CBLAS)
#undef FORTRAN
#undef CBLAS
#define FORTRAN(fn, Int)                                                                               \
    void fn(const char *, const char *, const Int *, const Int *, const double *, const double *,      \
            const Int *, const double *, double *, const Int *, size_t, size_t);
#define CBLAS(fn, Int)                                                                                 \
    void fn(int, int, int, Int, Int, double, const double *, Int, double, double *, Int);
FOR_EACH_SYRK(FORTRAN, CBLAS)
#undef FORTRAN
#undef CBLAS
#define FORTRAN(fn, inverse, Int) void fn(const char *, const Int *, double *, const Int *, Int *, size_t);
FOR_EACH_POTRF(FORTRAN)
#undef FORTRAN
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

template <typename T> const T alpha{};
template <> const double alpha<double> = 2.0;
template <> const Z alpha<Z>{2.0, -1.0};
template <typename T> const T beta{};
template <> const double beta<double> = -0.5;
template <> const Z beta<Z>{-0.5, 0.25};

static double conj_if(bool, double x) { return x; }
static Z conj_if(bool conj, Z x) { return conj ? std::conj(x) : x; }

// C = alpha op(A) op(B) + beta C in column-major order, all with padded leading dimensions.
// ta and tb are 'N', 'T' or 'C'.
template <typename T> struct Problem {
    int m, n, k;
    int64_t lda, ldb, ldc = m + 3;
    std::vector<T> a, b, c, expected;

    Problem(char ta, char tb) : Problem(ta, tb, 96, 80, 112, 115, 117) {}

    // With k = 1 and no transposition of A, only the first column of A is used, so that lda can be
    // too large for 32 bits. The same holds for a transposed B.
    static Problem huge_ld(int64_t ld) { return Problem('N', 'T', 330, 310, 1, ld, ld + 1); }

    bool correct() const {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < ldc; ++i) {
                const T got = c[i + j * ldc], want = expected[i + j * ldc];
                if (i < m ? !(std::abs(got - want) <= 1e-13 * std::abs(want)) : got != want) return false;
            }
        }
        return true;
    }

  private:
    Problem(char ta, char tb, int m, int n, int k, int64_t lda, int64_t ldb)
        : m(m), n(n), k(k), lda(lda), ldb(ldb), a(120 * 120), b(120 * 120), c(ldc * n) {
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> u(0.5, 2.0);
        for (auto *v : {&a, &b, &c}) {
            double *x = reinterpret_cast<double *>(v->data());
            for (size_t i = 0; i < v->size() * sizeof(T) / sizeof(double); ++i) x[i] = u(rng);
        }
        expected = c;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                T sum{};
                for (int p = 0; p < k; ++p) {
                    sum += conj_if(ta == 'C', a[ta != 'N' ? p + i * lda : i + p * lda]) *
                           conj_if(tb == 'C', b[tb != 'N' ? j + p * ldb : p + j * ldb]);
                }
                expected[i + j * ldc] = alpha<T> * sum + beta<T> * c[i + j * ldc];
            }
        }
    }
};

template <typename T>
static bool passed_through(const char *name, int count, int layout, int ta, int tb, int64_t big,
                           const Problem<T> &p) {
    const Call &l = last_call;
    return std::strcmp(l.name, name) == 0 && l.count == count + 1 && l.layout == layout && l.ta == ta &&
           l.tb == tb && l.m == 2 && l.n == 3 && l.k == 4 && l.lda == big && l.ldb == big + 1 &&
           l.ldc == big + 2 && l.alpha == alpha<T> && l.beta == beta<T> && l.a == p.a.data() &&
           l.b == p.b.data() && l.c == p.c.data();
}

// A leading dimension that only fits in 64 bits shows whether ILP64 arguments are truncated.
template <typename Int> static Int big_ld() { return sizeof(Int) == 8 ? static_cast<Int>((int64_t(1) << 33) + 7) : 400; }

// Fortran integers sit next to nonzero neighbors, so reading them with the wrong width fails.
template <typename Int, typename T, typename Fn>
static bool fortran_offloads(Fn fn, const char *ta, const char *tb, Problem<T> p) {
    const Int v[] = {static_cast<Int>(p.m),   static_cast<Int>(p.n),   static_cast<Int>(p.k), static_cast<Int>(p.lda),
                     static_cast<Int>(p.ldb), static_cast<Int>(p.ldc), -1};
    const int before = last_call.count;
    fn(ta, tb, &v[0], &v[1], &v[2], &alpha<T>, p.a.data(), &v[3], p.b.data(), &v[4], &beta<T>, p.c.data(), &v[5], 1, 1);
    return last_call.count == before && p.correct();
}

template <typename Int, typename T, typename Fn> static bool cblas_offloads(Fn fn, int ta, int tb, Problem<T> p) {
    const int before = last_call.count;
    fn(102, ta, tb, p.m, p.n, p.k, Scalar<T>::pass(alpha<T>), p.a.data(), static_cast<Int>(p.lda), p.b.data(),
       static_cast<Int>(p.ldb), Scalar<T>::pass(beta<T>), p.c.data(), static_cast<Int>(p.ldc));
    return last_call.count == before && p.correct();
}

// `target` is the function of the library that must receive the small product.
template <typename Int, typename T, typename Fn> static void test_fortran(Fn fn, const char *name, const char *target) {
    using P = Problem<T>;
    const Int big = big_ld<Int>();
    const bool large = fortran_offloads<Int, T>(fn, "T", "N", P('T', 'N')) &&
                       fortran_offloads<Int, T>(fn, "c", "C", P('C', 'C')) &&
                       fortran_offloads<Int, T>(fn, "N", "c", P('N', 'C')) &&
                       fortran_offloads<Int, T>(fn, "n", "t", P::huge_ld(big));
    P p('T', 'N');
    const int before = last_call.count;
    const Int w[] = {2, 3, 4, big, static_cast<Int>(big + 1), static_cast<Int>(big + 2), -1};
    fn("C", "N", &w[0], &w[1], &w[2], &alpha<T>, p.a.data(), &w[3], p.b.data(), &w[4], &beta<T>, p.c.data(), &w[5], 1, 1);
    report(name, large, passed_through(target, before, 102, 'C', 'N', big, p));
}

template <typename Int, typename T, typename Fn> static void test_cblas(Fn fn, const char *name) {
    using P = Problem<T>;
    const Int big = big_ld<Int>();
    const bool large = cblas_offloads<Int, T>(fn, 112, 111, P('T', 'N')) &&
                       cblas_offloads<Int, T>(fn, 113, 113, P('C', 'C')) &&
                       cblas_offloads<Int, T>(fn, 111, 113, P('N', 'C')) &&
                       cblas_offloads<Int, T>(fn, 111, 112, P::huge_ld(big));
    P p('T', 'N');
    const int before = last_call.count;
    fn(102, 113, 111, 2, 3, 4, Scalar<T>::pass(alpha<T>), p.a.data(), big, p.b.data(), big + 1,
       Scalar<T>::pass(beta<T>), p.c.data(), big + 2);
    report(name, large, passed_through(name, before, 102, 113, 111, big, p));
}

// Calls `fn` (layout, uplo, trans, n, k, a, lda, c, ldc) for large products C = 2 op(A) op(A)^T - 0.5 C, and
// checks the triangle and that the rest of C stays as it was.
template <typename Fn> static bool syrk_offloads(Fn fn, int layout, char uplo, char trans, int n, int k, int64_t lda) {
    const bool by_rows = (layout == 101) == (trans == 'N'); // rows of op(A) are contiguous
    const int64_t ldc = n + 3;
    std::vector<double> a((by_rows ? n : k) * (k == 1 ? 1 : lda) + n), c(ldc * n);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.5, 2.0);
    for (double &x : a) x = u(rng);
    for (double &x : c) x = u(rng);
    auto expected = c;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0;
            for (int64_t p = 0; p < k; ++p) {
                sum += by_rows ? a[i * lda + p] * a[j * lda + p] : a[p * lda + i] * a[p * lda + j];
            }
            const int64_t at = (layout == 101) == (uplo == 'L') ? i * ldc + j : j * ldc + i;
            expected[at] = 2.0 * sum - 0.5 * c[at];
        }
    }
    const int before = last_call.count;
    fn(layout, uplo, trans, n, k, a.data(), lda, c.data(), ldc);
    if (last_call.count != before) return false;
    for (int64_t i = 0; i < n * ldc; ++i) {
        const bool in_triangle = i % ldc < n && ((layout == 101) == (uplo == 'L') ? i % ldc <= i / ldc : i % ldc >= i / ldc);
        if (in_triangle ? !(std::abs(c[i] - expected[i]) <= 1e-13 * std::abs(expected[i])) : c[i] != expected[i]) return false;
    }
    return true;
}

static bool syrk_passed_through(const char *name, int count, int layout, int uplo, int trans, int64_t big,
                                const double *a, const double *c) {
    const Call &l = last_call;
    return std::strcmp(l.name, name) == 0 && l.count == count + 1 && l.layout == layout && l.ta == uplo &&
           l.tb == trans && l.m == 2 && l.k == 4 && l.lda == big && l.ldc == big + 1 && l.alpha == 2.0 &&
           l.beta == -0.5 && l.a == a && l.c == c;
}

template <typename Int, typename Fn> static void test_syrk_fortran(Fn fn, const char *name, const char *target) {
    const double al = 2.0, be = -0.5, a = 1;
    double c = 1;
    auto call = [&](int, char uplo, char trans, int n, int k, const double *a, int64_t lda, double *c, int64_t ldc) {
        const Int v[] = {static_cast<Int>(n), static_cast<Int>(k), static_cast<Int>(lda), static_cast<Int>(ldc), -1};
        fn(&uplo, &trans, &v[0], &v[1], &al, a, &v[2], &be, c, &v[3], 1, 1);
    };
    bool large = true;
    for (char uplo : {'U', 'L'}) {
        for (char trans : {'N', 'T', 'C'}) large = large && syrk_offloads(call, 102, uplo, trans, 96, 80, 101);
    }
    large = large && syrk_offloads(call, 102, 'U', 'N', 460, 1, big_ld<Int>() + 460);
    const int before = last_call.count;
    const int64_t big = big_ld<Int>();
    call(102, 'l', 'C', 2, 4, &a, big, &c, big + 1);
    report(name, large, syrk_passed_through(target, before, 102, 'l', 'C', big, &a, &c));
}

template <typename Int, typename Fn> static void test_syrk_cblas(Fn fn, const char *name) {
    auto call = [&](int layout, char uplo, char trans, int n, int k, const double *a, int64_t lda, double *c, int64_t ldc) {
        fn(layout, uplo == 'U' ? 121 : 122, trans == 'N' ? 111 : trans == 'T' ? 112 : 113, n, k, 2.0, a,
           static_cast<Int>(lda), -0.5, c, static_cast<Int>(ldc));
    };
    bool large = true;
    for (int layout : {101, 102}) {
        for (char uplo : {'U', 'L'}) {
            for (char trans : {'N', 'T', 'C'}) large = large && syrk_offloads(call, layout, uplo, trans, 96, 80, 101);
        }
    }
    large = large && syrk_offloads(call, 102, 'L', 'N', 460, 1, big_ld<Int>() + 460);
    const double a = 1;
    double c = 1;
    const int before = last_call.count;
    const int64_t big = big_ld<Int>();
    call(101, 'U', 'C', 2, 4, &a, big, &c, big + 1);
    report(name, large, syrk_passed_through(name, before, 101, 121, 113, big, &a, &c));
}

// A large matrix must reach the library only as two blocks on the diagonal, of 256 and 44 rows.
template <typename Int, typename Fn> static bool potrf_offloads(Fn fn, const char *name, char uplo) {
    const int n = 300;
    const Int v[] = {n, n + 5, -1};
    Int info[] = {-7, -7};
    std::vector<double> l(n * n), a((n + 5) * n);
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1, 1);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) l[i * n + j] = i == j ? 10 + u(rng) : u(rng);
    }
    for (double &x : a) x = u(rng);
    auto expected = a;
    const bool upper = uplo == 'U' || uplo == 'u';
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0;
            for (int k = 0; k <= j; ++k) sum += l[i * n + k] * l[j * n + k];
            const int at = upper ? i * (n + 5) + j : j * (n + 5) + i;
            a[at] = sum;
            expected[at] = l[i * n + j];
        }
    }
    const int before = last_call.count;
    fn(&uplo, &v[0], a.data(), &v[1], &info[0], 1);
    if (last_call.count != before + 2 || last_call.n != 44 || std::strcmp(last_call.name, name) != 0) return false;
    if (info[0] != 0 || info[1] != -7) return false;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n + 5; ++j) {
            const bool in_triangle = j < n && (upper ? j <= i : j >= i);
            const double got = a[i * (n + 5) + j], want = expected[i * (n + 5) + j];
            if (in_triangle ? !(std::abs(got - want) <= 1e-13) : got != want) return false;
        }
    }
    return true;
}

template <typename Int, typename Fn> static void test_potrf(Fn fn, const char *name) {
    const bool large = potrf_offloads<Int>(fn, name, 'U') && potrf_offloads<Int>(fn, name, 'L');
    double a = 1;
    const Int v[] = {2, big_ld<Int>(), -1};
    Int info = -7;
    const int before = last_call.count;
    fn("l", &v[0], &a, &v[1], &info, 1);
    const Call &l = last_call;
    report(name, large, l.count == before + 1 && std::strcmp(l.name, name) == 0 && l.ta == 'l' && l.n == 2 &&
                            l.lda == v[1] && l.a == &a && info == 0);
}

template <typename Int, typename T> static void test_hook(void *plugin, const char *name, const char *target) {
    using Fn = void (*)(const char *, const char *, const Int *, const Int *, const Int *, const T *, const T *,
                        const Int *, const T *, const Int *, const T *, T *, const Int *, size_t, size_t);
    if (Fn fn = reinterpret_cast<Fn>(dlsym(plugin, name))) {
        test_fortran<Int, T>(fn, name, target);
    } else {
        std::printf("FAIL %s not found\n", name);
        ++failures;
    }
}

template <typename Int> static void test_plugin(const char *path) {
    void *plugin = dlopen(path, RTLD_NOW);
    if (!plugin) {
        std::printf("FAIL %s\n", dlerror());
        ++failures;
        return;
    }
    hook_ilp64 = sizeof(Int) == 8;
    test_hook<Int, double>(plugin, "hook_dgemm", "flexiblas_chain_dgemm_");
    test_hook<Int, Z>(plugin, "hook_zgemm", "flexiblas_chain_zgemm_");
    using Syrk = void (*)(const char *, const char *, const Int *, const Int *, const double *, const double *,
                          const Int *, const double *, double *, const Int *, size_t, size_t);
    if (Syrk fn = reinterpret_cast<Syrk>(dlsym(plugin, "hook_dsyrk"))) {
        test_syrk_fortran<Int>(fn, "hook_dsyrk", "flexiblas_chain_dsyrk_");
    } else {
        std::printf("FAIL hook_dsyrk not found\n");
        ++failures;
    }
}

// Must run before this process makes a large call.
static void test_fork() {
    double x[4] = {1, 2, 3, 4}, y[4] = {};
    cblas_dgemm(102, 111, 111, 2, 2, 2, 1.0, x, 2, x, 2, 0.0, y, 2);
    const pid_t child = fork();
    if (child == 0) {
        feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
        _exit(cblas_offloads<int, double>(cblas_dgemm, 112, 111, Problem<double>('T', 'N')) ? 0 : 1);
    }
    int status = -1;
    const bool ok = child > 0 && waitpid(child, &status, 0) == child && status == 0;
    std::printf("%s offload in a forked child, with floating-point traps\n", ok ? "PASS" : "FAIL");
    failures += !ok;
}

// c[0][0] adds only products of a large and a tiny entry, so these must run on the CPU.
static void make_refused_calls() {
    const int n = 64;
    std::vector<double> a(n * n, 1.0), b(n * n, 1.0), c(n * n);
    for (int k = 0; k < n; ++k) (k % 2 ? a[k * n] : b[k]) = 1.1e-20;
    for (int i = 0; i < 20; ++i) {
        cblas_dgemm(102, 111, 111, n, n, n, 1.0, a.data(), n, b.data(), n, 0.0, c.data(), n);
    }
}

int main(int argc, char **argv) {
    if (argc == 3 && std::strcmp(argv[1], "--hook") == 0) {
        test_plugin<int>(argv[2]);
    } else if (argc == 3 && std::strcmp(argv[1], "--hook64") == 0) {
        test_plugin<int64_t>(argv[2]);
    } else if (argc == 2 && std::strcmp(argv[1], "--refused") == 0) {
        make_refused_calls();
        return 0;
    } else if (argc > 1) {
        return 0;
    } else {
        test_fork();
        feclearexcept(FE_ALL_EXCEPT);
#define FORTRAN(fn, Int, T) test_fortran<Int, T>(fn, #fn, #fn);
#define CBLAS(fn, Int, T) test_cblas<Int, T>(fn, #fn);
        FOR_EACH_GEMM(FORTRAN, CBLAS)
#define SYRK_FORTRAN(fn, Int) test_syrk_fortran<Int>(fn, #fn, #fn);
#define SYRK_CBLAS(fn, Int) test_syrk_cblas<Int>(fn, #fn);
        FOR_EACH_SYRK(SYRK_FORTRAN, SYRK_CBLAS)
#define POTRF(fn, inverse, Int) test_potrf<Int>(fn, #fn);
        FOR_EACH_POTRF(POTRF)
    }
    std::printf(failures ? "%d SHIM SYMBOL TEST(S) FAILED\n" : "ALL SHIM SYMBOL TESTS PASS\n", failures);
    return failures ? 1 : 0;
}

#endif
