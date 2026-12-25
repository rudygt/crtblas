// A complete FP128 matrix product on the CPU: residues modulo twelve primes of 22 bits, one ordinary DGEMM for each
// prime, then the CRT. It scales, truncates and rounds like crtblas, so the results have the same bits as on a GPU.
//
//   cpu_qgemm <OpenBLAS or another BLAS library> [<crtblas library> <part of the device name>]
//
// On a Mac, the BLAS library is /System/Library/Frameworks/Accelerate.framework/Accelerate.
// With a crtblas library, it first compares the bits of 76,609 results with those of the GPU. Then it measures the speed.
// Subnormal numbers, infinities and NaN are not handled. The primes are chosen for K <= 2048.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#ifdef __APPLE__ // its compiler has neither OpenMP nor __float128
#include <dispatch/dispatch.h>
#include "soft_quad.hpp"
using quad = soft_quad;
#elif defined(__aarch64__)
using quad = long double; // the same format on ARM64 Linux
#else
using quad = __float128;
#endif

#ifdef _WIN32
#include <windows.h>
static void *open_library(const char *path) {
    char full[MAX_PATH] = "";
    GetFullPathNameA(path, MAX_PATH, full, nullptr);
    HMODULE lib = LoadLibraryExA(full, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); // also finds DLLs in the same folder
    if (!lib) lib = LoadLibraryA(path);
    if (!lib) std::printf("cannot open %s: Windows error %lu\n", path, GetLastError());
    return reinterpret_cast<void *>(lib);
}
static void *find(void *lib, const char *name) {
    return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name));
}
#else
#include <dlfcn.h>
static void *open_library(const char *path) {
    void *lib = dlopen(path, RTLD_NOW);
    if (!lib) std::printf("cannot open %s\n", dlerror());
    return lib;
}
static void *find(void *lib, const char *name) { return dlsym(lib, name); }
#endif

using u64 = uint64_t;
using u128 = unsigned __int128;
using Dgemm = void (*)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t, const double *,
                       int64_t, double, double *, int64_t);

constexpr int PRIMES = 12, KMAX = 2048;
static u64 prime[PRIMES], power[PRIMES][4]; // power[c][i] = 2^(30 i) mod prime[c]
static double prime_d[PRIMES], inverse[PRIMES];
static u64 crt[PRIMES], rest[PRIMES][5], product[5]; // rest[c] = product / prime[c], crt[c] = its inverse mod prime[c]

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Calls f(i) for 0 <= i < n on all cores
template <class F>
static void parallel(int64_t n, F f) {
#ifdef __APPLE__
    dispatch_apply_f(size_t(n), DISPATCH_APPLY_AUTO, &f, [](void *g, size_t i) { (*static_cast<F *>(g))(int64_t(i)); });
#else
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) f(i);
#endif
}

static u64 pow_mod(u64 b, u64 e, u64 m) {
    u64 r = 1;
    for (b %= m; e; e >>= 1, b = b * b % m) if (e & 1) r = r * b % m;
    return r;
}

static void multiply(u64 *x, u64 y) {
    u128 carry = 0;
    for (int i = 0; i < 5; ++i) { carry += u128(x[i]) * y; x[i] = u64(carry); carry >>= 64; }
}

static void setup() {
    // Residues are at most m / 2 in size, and the sum of K products must be exact in FP64: K (m / 2)^2 < 2^53
    u64 m = 2 * u64(std::sqrt(double(((1ull << 53) - 1) / KMAX)));
    for (int n = 0; n < PRIMES; --m) {
        bool is_prime = m % 2;
        for (u64 d = 3; is_prime && d * d <= m; d += 2) is_prime = m % d;
        if (is_prime) prime[n++] = m;
    }
    product[0] = 1;
    for (int c = 0; c < PRIMES; ++c) {
        multiply(product, prime[c]);
        prime_d[c] = double(prime[c]);
        inverse[c] = 1 / prime_d[c];
        for (int i = 0; i < 4; ++i) power[c][i] = pow_mod(2, 30 * i, prime[c]);
        rest[c][0] = 1;
        u64 r = 1;
        for (int d = 0; d < PRIMES; ++d) {
            if (d == c) continue;
            multiply(rest[c], prime[d]);
            r = r * (prime[d] % prime[c]) % prime[c];
        }
        crt[c] = pow_mod(r, prime[c] - 2, prime[c]);
    }
}

// Scale each of `rows` vectors of length K to integers of P bits, and store their residues in [-m/2, m/2].
// Element k of vector i is X[i * row_step + k * step].
static void split(const quad *X, int64_t rows, int64_t K, int64_t row_step, int64_t step, int P,
                  std::vector<double> *residues, std::vector<int> &exponent) {
    parallel(rows, [&](int64_t i) {
        int largest = 0;
        u64 w[2];
        for (int64_t k = 0; k < K; ++k) {
            std::memcpy(w, &X[i * row_step + k * step], 16);
            largest = std::max(largest, int(w[1] >> 48 & 0x7FFF));
        }
        exponent[i] = largest ? largest - 16382 : 0;
        for (int64_t k0 = 0; k0 < K; k0 += 64) {
            u64 limb[4][64]; // 30 bits each
            bool negative[64];
            const int n = int(std::min<int64_t>(64, K - k0));
            for (int k = 0; k < n; ++k) {
                std::memcpy(w, &X[i * row_step + (k0 + k) * step], 16);
                const int e = int(w[1] >> 48 & 0x7FFF), shift = e - 16495 + P - exponent[i];
                u128 m = e ? u128(1) << 112 | u128(w[1] & 0xFFFFFFFFFFFFull) << 64 | w[0] : 0;
                m = shift >= 0 ? m << shift : shift > -113 ? m >> -shift : 0;
                negative[k] = w[1] >> 63;
                for (int j = 0; j < 4; ++j) limb[j][k] = u64(m >> (30 * j)) & 0x3FFFFFFF;
            }
            for (int c = 0; c < PRIMES; ++c) {
                double *out = &residues[c][i * row_step + k0 * step];
                for (int k = 0; k < n; ++k) {
                    const u64 v = limb[0][k] * power[c][0] + limb[1][k] * power[c][1] + limb[2][k] * power[c][2] +
                                  limb[3][k] * power[c][3];
                    double r = double(int64_t(v - u64(double(v) * inverse[c]) * prime[c]));
                    r -= prime_d[c] * std::rint(r * inverse[c]);
                    out[k * step] = negative[k] ? -r : r;
                }
            }
        }
    });
}

// CRT, then one rounding to nearest even: the integer with residues r, times 2^e
static quad reconstruct(const u64 *r, int e) {
    u64 S[6] = {};
    double turns = 0; // how often the sum contains the product of all primes
    for (int c = 0; c < PRIMES; ++c) {
        const u64 v = r[c] * crt[c] % prime[c];
        turns += double(v) * inverse[c];
        u128 carry = 0;
        for (int i = 0; i < 5; ++i) { carry += u128(rest[c][i]) * v + S[i]; S[i] = u64(carry); carry >>= 64; }
    }
    const u64 t = u64(std::rint(turns));
    u128 carry = 0;
    u64 borrow = 0;
    for (int i = 0; i < 5; ++i) {
        carry += u128(product[i]) * t;
        const u128 d = u128(S[i]) - u64(carry) - borrow;
        S[i] = u64(d);
        borrow = u64(d >> 64) & 1;
        carry >>= 64;
    }
    const bool negative = S[4] >> 63;
    if (negative) {
        u64 one = 1;
        for (int i = 0; i < 5; ++i) { S[i] = ~S[i] + one; one = one && !S[i]; }
    }
    int top = -1;
    for (int i = 4; i >= 0 && top < 0; --i) if (S[i]) top = 64 * i + 63 - __builtin_clzll(S[i]);
    if (top < 0) return 0;
    auto bits = [&](int at) { // 64 bits of S from position `at`
        const int i = at / 64, b = at % 64;
        return b ? S[i] >> b | S[i + 1] << (64 - b) : S[i];
    };
    u128 mantissa;
    const int shift = top - 112;
    if (shift <= 0) {
        mantissa = (u128(S[1]) << 64 | S[0]) << -shift;
    } else {
        mantissa = (u128(bits(shift + 64)) << 64 | bits(shift)) & ((u128(1) << 113) - 1);
        bool below_half = false; // any bit below the first one that is cut off
        for (int i = 0; i < 5; ++i) {
            const int left = shift - 1 - 64 * i;
            if (left >= 64) below_half |= S[i] != 0;
            else if (left > 0) below_half |= (S[i] & ((1ull << left) - 1)) != 0;
        }
        if ((bits(shift - 1) & 1) && (below_half || (mantissa & 1))) ++mantissa;
        if (mantissa >> 113) { mantissa >>= 1; ++top; }
    }
    const u64 w[2] = {u64(mantissa), (u64(mantissa >> 64) & 0xFFFFFFFFFFFFull) | u64(top + e + 16383) << 48 | u64(negative) << 63};
    quad x;
    std::memcpy(&x, w, 16);
    return x;
}

// C = A * B, all in row-major order. seconds: split, products, reconstruction
static void qgemm(Dgemm dgemm, int64_t M, int64_t N, int64_t K, const quad *A, const quad *B, quad *C, double *seconds) {
    const int P = std::min(120, std::max(114, int(std::floor((252.5 - std::log2(double(K))) * 0.5)))); // as in crtblas
    std::vector<double> a[PRIMES], b[PRIMES], sum[PRIMES];
    std::vector<int> ea(M), eb(N);
    for (int c = 0; c < PRIMES; ++c) { a[c].resize(M * K); b[c].resize(K * N); sum[c].resize(M * N); }
    const double t0 = now();
    split(A, M, K, K, 1, P, a, ea);
    split(B, N, K, 1, N, P, b, eb);
    const double t1 = now();
    for (int c = 0; c < PRIMES; ++c) dgemm(101, 111, 111, M, N, K, 1, a[c].data(), K, b[c].data(), N, 0, sum[c].data(), N);
    const double t2 = now();
    parallel(M, [&](int64_t i) {
        for (int64_t j = 0; j < N; ++j) {
            u64 r[PRIMES];
            for (int c = 0; c < PRIMES; ++c) {
                const double s = sum[c][i * N + j], x = std::fma(-std::rint(s * inverse[c]), prime_d[c], s);
                r[c] = u64(x < 0 ? x + prime_d[c] : x);
            }
            C[i * N + j] = reconstruct(r, ea[i] + eb[j] - 2 * P);
        }
    });
    seconds[0] = t1 - t0;
    seconds[1] = t2 - t1;
    seconds[2] = now() - t2;
}

// Random numbers with all 113 bits, and exponents up to `spread` away from 0
static std::vector<quad> random_matrix(int64_t size, int seed, int spread) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<quad> v(size);
    for (quad &x : v) {
        x = quad(u(rng)) + quad(u(rng)) * quad(0x1p-54);
        if (spread) x *= quad(std::ldexp(1.0, int(rng() % (2 * spread + 1)) - spread));
    }
    return v;
}

static bool compare_with_gpu(Dgemm dgemm, const char *path, const char *device) {
    struct F128 { u64 lo, hi; }; // crtblas_f128_t
    void *lib = open_library(path);
    if (!lib) { std::printf("cannot open %s\n", path); return false; }
    const auto create = reinterpret_cast<void *(*)(const char *)>(find(lib, "crtblas_create"));
    const auto gpu_qgemm = reinterpret_cast<int (*)(void *, int, int, int, int64_t, int64_t, int64_t, F128, const void *, int64_t,
        const void *, int64_t, F128, void *, int64_t, void *)>(find(lib, "crtblas_qgemm"));
    void *gpu = create && gpu_qgemm ? create(device) : nullptr;
    if (!gpu) { std::printf("cannot use %s\n", device); return false; }
    size_t different = 0, all = 0;
    const struct { int64_t M, N, K; int spread; } sizes[] = {{129, 97, 211, 0}, {200, 150, 2048, 0}, {150, 200, 2048, 30}, {64, 64, 2000, 200}};
    for (const auto &s : sizes) {
        const std::vector<quad> A = random_matrix(s.M * s.K, 1, s.spread), B = random_matrix(s.K * s.N, 2, s.spread);
        std::vector<quad> cpu(s.M * s.N), other(s.M * s.N);
        double seconds[3];
        qgemm(dgemm, s.M, s.N, s.K, A.data(), B.data(), cpu.data(), seconds);
        const F128 one{0, 0x3FFFull << 48}, zero{0, 0};
        if (const int rc = gpu_qgemm(gpu, 101, 111, 111, s.M, s.N, s.K, one, A.data(), s.K, B.data(), s.N, zero, other.data(), s.N, nullptr)) {
            std::printf("crtblas_qgemm returned %d\n", rc);
            return false;
        }
        for (size_t i = 0; i < cpu.size(); ++i) different += std::memcmp(&cpu[i], &other[i], 16) != 0;
        all += cpu.size();
    }
    std::printf("CPU and %s: %zu of %zu results have different bits\n", device, different, all);
    return different == 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { std::puts("usage: cpu_qgemm <BLAS library> [<crtblas library> <device>]"); return 1; }
    void *blas = open_library(argv[1]);
    if (!blas) return 1;
    Dgemm dgemm = nullptr;
    for (const char *name : {"scipy_cblas_dgemm64_", "cblas_dgemm64_", "cblas_dgemm"})
        if (!dgemm) dgemm = reinterpret_cast<Dgemm>(find(blas, name));
    if (!dgemm) { std::puts("no DGEMM in this library"); return 1; }
    setup();
    if (argc > 3 && !compare_with_gpu(dgemm, argv[2], argv[3])) return 1;
    for (const int64_t N : {512, 1024, 2048}) {
        const std::vector<quad> A = random_matrix(N * N, 3, 0), B = random_matrix(N * N, 4, 0);
        std::vector<quad> C(N * N);
        double best = 1e9, part[3] = {};
        for (int r = 0; r < 4; ++r) {
            double s[3];
            qgemm(dgemm, N, N, N, A.data(), B.data(), C.data(), s);
            if (s[0] + s[1] + s[2] < best) { best = s[0] + s[1] + s[2]; std::copy_n(s, 3, part); }
        }
        const double flop = 2.0 * N * N * N;
        std::printf("N = %4d: %6.1f ms = %5.1f GFLOPS (split %.1f, products %.1f, reconstruction %.1f ms)\n", int(N), best * 1e3,
                    flop / best * 1e-9, part[0] * 1e3, part[1] * 1e3, part[2] * 1e3);
        if (N == 512) {
            const double start = now();
            parallel(N, [&](int64_t i) {
                for (int64_t j = 0; j < N; ++j) {
                    quad x = 0;
                    for (int64_t k = 0; k < N; ++k) x += A[i * N + k] * B[k * N + j];
                    C[i * N + j] = x;
                }
            });
            const double t = now() - start;
            std::printf("          plain __float128 loop: %.0f ms = %.2f GFLOPS\n", t * 1e3, flop / t * 1e-9);
        }
        std::fflush(stdout);
    }
}
