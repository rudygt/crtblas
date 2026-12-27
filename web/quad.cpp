// The CPU part of the browser demo, compiled to WebAssembly. There, `long double` is IEEE binary128.
// Build: make web/quad.wasm
#include <stddef.h>
#include <stdint.h>

using quad = long double;
static_assert(sizeof(quad) == 16 && __LDBL_MANT_DIG__ == 113, "long double must be binary128");
#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

static const quad kPi = 3.14159265358979323846264338327950288419716939937510L;
static const quad kLn2 = 0.693147180559945309417232121458176568075500134360255L;

extern unsigned char __heap_base;
static uintptr_t heap_top = 0;

// Memory for the caller. free_all() releases everything at once.
EXPORT(alloc) void *alloc(size_t bytes) {
    if (heap_top == 0) heap_top = (reinterpret_cast<uintptr_t>(&__heap_base) + 15) & ~uintptr_t(15);
    const uintptr_t at = heap_top;
    heap_top += (bytes + 15) & ~size_t(15);
    const size_t have = __builtin_wasm_memory_size(0) * size_t(65536);
    if (heap_top > have && __builtin_wasm_memory_grow(0, (heap_top - have + 65535) / 65536) == size_t(-1)) return nullptr;
    return reinterpret_cast<void *>(at);
}
EXPORT(free_all) void free_all() { heap_top = 0; }

static quad sqrt_q(quad x) {
    if (x == 0) return 0;
    quad r = __builtin_sqrt(static_cast<double>(x));
    for (int i = 0; i < 2; ++i) r = (r + x / r) / 2;
    return r;
}

static quad exp_q(quad x) {
    const int k = static_cast<int>(static_cast<double>(x / kLn2) + (x < 0 ? -0.5 : 0.5));
    const quad r = x - k * kLn2;
    quad sum = 1, term = 1;
    for (int i = 1; i < 32; ++i) { term = term * r / i; sum += term; }
    for (int i = 0; i < (k < 0 ? -k : k); ++i) sum = k < 0 ? sum / 2 : sum * 2;
    return sum;
}

// cos(pi j / (2 n)) for 0 <= j <= n, from a Taylor series with an argument of at most pi / 4
static quad cos_quarter(int j, int n) {
    const bool use_sin = 2 * j > n;
    const quad x = kPi * (use_sin ? n - j : j) / (2 * n);
    quad term = use_sin ? x : 1, sum = term;
    for (int i = use_sin ? 2 : 1; i < 36; i += 2) { term = -term * x * x / (i * (i + 1)); sum += term; }
    return sum;
}

// Cosine transform: C[k][i] = c_k cos(pi k (2 i + 1) / (2 n)), an orthogonal matrix. One frequency k per row.
EXPORT(make_dct) void make_dct(int n, quad *c) {
    quad *table = static_cast<quad *>(alloc(sizeof(quad) * (n + 1)));
    for (int j = 0; j <= n; ++j) table[j] = cos_quarter(j, n);
    const quad scale = sqrt_q(quad(2) / n), first = sqrt_q(quad(1) / n);
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            int j = static_cast<int>(static_cast<int64_t>(k) * (2 * i + 1) % (4 * n)); // the period is 4 n
            if (j > 2 * n) j = 4 * n - j;
            const quad v = j > n ? -table[2 * n - j] : table[j];
            c[k * n + i] = (k == 0 ? first : scale) * v;
        }
    }
}

// out[k][i] = c[k][i] * g_k, or c[k][i] / g_k, where the fog weakens frequency k by g_k = exp(-strength sqrt(k / n))
EXPORT(scale_rows) void scale_rows(int n, const quad *c, double strength, int inverse, quad *out) {
    for (int k = 0; k < n; ++k) {
        const quad g = exp_q((inverse ? 1 : -1) * quad(strength) * sqrt_q(quad(k) / n));
        for (int i = 0; i < n; ++i) out[k * n + i] = c[k * n + i] * g;
    }
}

// Rounds to `bits` significant bits, to nearest and ties to even
EXPORT(round_bits) void round_bits(const quad *x, int count, int bits, quad *out) {
    for (int i = 0; i < count; ++i) {
        unsigned __int128 v;
        __builtin_memcpy(&v, &x[i], 16);
        const int drop = 113 - bits;
        if (drop > 0) {
            const unsigned __int128 one = 1, half = one << (drop - 1), rest = v & ((one << drop) - 1);
            v -= rest;
            if (rest > half || (rest == half && ((v >> drop) & 1))) v += one << drop;
        }
        __builtin_memcpy(&out[i], &v, 16);
    }
}

EXPORT(from_bytes) void from_bytes(const uint8_t *in, int count, quad *out) {
    for (int i = 0; i < count; ++i) out[i] = in[i];
}

EXPORT(to_doubles) void to_doubles(const quad *in, int count, double *out) {
    for (int i = 0; i < count; ++i) out[i] = static_cast<double>(in[i]);
}

// Largest difference between x and the original bytes, computed in FP128
EXPORT(max_error) double max_error(const quad *x, const uint8_t *original, int count) {
    quad worst = 0;
    for (int i = 0; i < count; ++i) {
        // Most numbers are clearly not the worst one, which FP64 shows much faster
        if (__builtin_fabs(static_cast<double>(x[i]) - original[i]) + 1e-12 < static_cast<double>(worst)) continue;
        const quad d = x[i] < original[i] ? original[i] - x[i] : x[i] - original[i];
        if (d > worst) worst = d;
    }
    return static_cast<double>(worst);
}

// Plain FP128 product of one row, to time the CPU: c[0..n) = a[0..k) * b[k][n]
EXPORT(row_product) void row_product(const quad *a, const quad *b, int n, int k, quad *c) {
    for (int j = 0; j < n; ++j) c[j] = 0;
    for (int l = 0; l < k; ++l)
        for (int j = 0; j < n; ++j) c[j] += a[l] * b[l * n + j];
}
