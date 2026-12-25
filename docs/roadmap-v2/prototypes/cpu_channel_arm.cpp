// Times one residue channel of a matrix product on ARM64 processors, with packed inputs, and checks the results exactly.
// The counterpart of cpu_channel.cpp, which is for x86-64.
//
//   clang++ -O3 -std=c++17 -mcpu=native cpu_channel_arm.cpp -o cpu_channel_arm        (g++ on Linux, with -pthread)
//   ./cpu_channel_arm [<threads> ...]
//
// It contains the kernels that the processor of this computer has:
//
// smmla  signed residues of 8 bits, matrix instruction (I8MM: ARMv8.6, Apple M2 and later)
// sdot   signed residues of 8 bits, dot product (ARMv8.2 and later, Apple M1)
// smlal  signed residues of 13 bits, ordinary multiply-add (every ARM64 processor)
#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <pthread.h>
#endif

constexpr int MR = 8, NR = 12; // elements of C per call: 24 registers of sums
#define ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

#ifdef __ARM_FEATURE_MATMUL_INT8
struct Smmla {
    using Element = int8_t;
    static constexpr const char *NAME = "smmla,  8 bits";
    static constexpr int GROUP = 8, KC = 512, MODULUS = 251, CHANNELS = 34;
    static void kernel(const int8_t *a, const int8_t *b, int32_t *t) {
#define PAIRS(X) X(0) X(1) X(2) X(3)
#define ZERO(r) int32x4_t c##r##0 = vdupq_n_s32(0), c##r##1 = c##r##0, c##r##2 = c##r##0, c##r##3 = c##r##0, \
                          c##r##4 = c##r##0, c##r##5 = c##r##0;
        PAIRS(ZERO)
        for (int k = 0; k < KC / GROUP; ++k, a += 8 * MR, b += 8 * NR) {
            const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), a2 = vld1q_s8(a + 32), a3 = vld1q_s8(a + 48);
#define COLUMNS(n) { const int8x16_t y = vld1q_s8(b + 16 * n); \
            c0##n = vmmlaq_s32(c0##n, a0, y); c1##n = vmmlaq_s32(c1##n, a1, y); \
            c2##n = vmmlaq_s32(c2##n, a2, y); c3##n = vmmlaq_s32(c3##n, a3, y); }
            COLUMNS(0) COLUMNS(1) COLUMNS(2) COLUMNS(3) COLUMNS(4) COLUMNS(5)
        }
#define PUT(r, n) vst1_s32(t + 2 * r * NR + 2 * n, vget_low_s32(c##r##n)); \
                  vst1_s32(t + (2 * r + 1) * NR + 2 * n, vget_high_s32(c##r##n));
#define STORE(r) PUT(r, 0) PUT(r, 1) PUT(r, 2) PUT(r, 3) PUT(r, 4) PUT(r, 5)
        PAIRS(STORE)
#undef ZERO
#undef STORE
    }
};

#endif

// 8 rows of 12 sums, one register for 4 of them
#define ZERO(r) int32x4_t c##r##0 = vdupq_n_s32(0), c##r##1 = c##r##0, c##r##2 = c##r##0;
#define STORE(r) vst1q_s32(t + r * NR, c##r##0); vst1q_s32(t + r * NR + 4, c##r##1); vst1q_s32(t + r * NR + 8, c##r##2);

#ifdef __ARM_FEATURE_DOTPROD
struct Sdot {
    using Element = int8_t;
    static constexpr const char *NAME = "sdot,   8 bits";
    static constexpr int GROUP = 4, KC = 512, MODULUS = 251, CHANNELS = 34;
    static void kernel(const int8_t *a, const int8_t *b, int32_t *t) {
        ROWS(ZERO)
        for (int k = 0; k < KC / GROUP; ++k, a += 4 * MR, b += 4 * NR) {
            const int8x16_t x[2] = {vld1q_s8(a), vld1q_s8(a + 16)};
            const int8x16_t y0 = vld1q_s8(b), y1 = vld1q_s8(b + 16), y2 = vld1q_s8(b + 32);
#define STEP(r) c##r##0 = vdotq_laneq_s32(c##r##0, y0, x[r / 4], r % 4); c##r##1 = vdotq_laneq_s32(c##r##1, y1, x[r / 4], r % 4); \
                c##r##2 = vdotq_laneq_s32(c##r##2, y2, x[r / 4], r % 4);
            ROWS(STEP)
#undef STEP
        }
        ROWS(STORE)
    }
};

#endif
struct Smlal {
    using Element = int16_t;
    static constexpr const char *NAME = "smlal, 13 bits";
    static constexpr int GROUP = 1, KC = 128, MODULUS = 8191, CHANNELS = 20;
    static void kernel(const int16_t *a, const int16_t *b, int32_t *t) {
        ROWS(ZERO)
        for (int k = 0; k < KC; ++k, a += MR, b += NR) {
            const int16x8_t x = vld1q_s16(a);
            const int16x4_t y0 = vld1_s16(b), y1 = vld1_s16(b + 4), y2 = vld1_s16(b + 8);
#define STEP(r) c##r##0 = vmlal_laneq_s16(c##r##0, y0, x, r); c##r##1 = vmlal_laneq_s16(c##r##1, y1, x, r); \
                c##r##2 = vmlal_laneq_s16(c##r##2, y2, x, r);
            ROWS(STEP)
        }
        ROWS(STORE)
    }
};

template <class Kernel>
static void measure(int64_t N, int threads) {
    using Element = typename Kernel::Element;
    constexpr int G = Kernel::GROUP, KC = Kernel::KC, m = Kernel::MODULUS;
    const int64_t K = N, panels_a = (N + MR - 1) / MR, panels_b = N / NR, M = panels_a * MR, columns = panels_b * NR, blocks = K / KC;
    std::mt19937 rng(1);
    // Order of A: [block of KC products][panel][group][row][product in the group], and the same for B
    std::vector<Element> A(M * K), B(columns * K);
    std::vector<int32_t> C(M * columns);
    for (Element &x : A) x = Element(int(rng() % m) - m / 2);
    for (Element &x : B) x = Element(int(rng() % m) - m / 2);

    auto multiply = [&] {
        std::atomic<int64_t> next{0};
        auto work = [&] {
#ifdef __APPLE__
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); // prefer the fast cores
#endif
            std::vector<int32_t> sum(M * NR);
            int32_t t[MR * NR];
            for (int64_t j; (j = next++) < panels_b;) {
                std::fill(sum.begin(), sum.end(), 0);
                for (int64_t q = 0; q < blocks; ++q) {
                    for (int64_t i = 0; i < panels_a; ++i) {
                        Kernel::kernel(&A[(q * panels_a + i) * MR * KC], &B[(q * panels_b + j) * NR * KC], t);
                        int32_t *s = &sum[i * MR * NR];
                        // 13 bits: add a small number with the same remainder. 8-bit sums fit in 32 bits for every K.
                        if (G == 1) for (int e = 0; e < MR * NR; ++e) s[e] += t[e] - int32_t(vcvtns_s32_f32(float(t[e]) / m)) * m;
                        else for (int e = 0; e < MR * NR; ++e) s[e] += t[e];
                    }
                }
                for (int64_t i = 0; i < M; ++i) std::copy_n(&sum[i * NR], NR, &C[i * columns + j * NR]);
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < threads; ++i) pool.emplace_back(work);
        for (std::thread &t : pool) t.join();
    };
    multiply();
    std::vector<double> ms;
    for (int r = 0; r < 30; ++r) {
        const auto start = std::chrono::steady_clock::now();
        multiply();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    int wrong = 0;
    for (int s = 0; s < 300; ++s) {
        const int64_t row = rng() % M, col = rng() % columns;
        int64_t x = 0;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t q = k / KC, g = k % KC / G, l = k % G;
            x += int64_t(A[(q * panels_a + row / MR) * MR * KC + (g * MR + row % MR) * G + l]) *
                 B[(q * panels_b + col / NR) * NR * KC + (g * NR + col % NR) * G + l];
        }
        wrong += (x - C[row * columns + col]) % m != 0;
    }
    std::sort(ms.begin(), ms.end());
    const double median = ms[ms.size() / 2], products = double(M) * double(columns) * double(K);
    std::printf("%s, N = %d, %d threads: %5.2f ms per channel = %.2f TMAC/s (best %.2f). %d channels: %3.0f FP128 GFLOPS for this step alone (%d of 300 wrong)\n",
                Kernel::NAME, int(N), threads, median, products / median * 1e-9, products / ms[0] * 1e-9, Kernel::CHANNELS,
                2 * products / (Kernel::CHANNELS * median) * 1e-6, wrong);
}

int main(int argc, char **argv) {
    std::vector<int> threads;
    for (int i = 1; i < argc; ++i) threads.push_back(std::atoi(argv[i]));
    if (threads.empty()) threads.push_back(int(std::thread::hardware_concurrency()));
    for (const int t : threads) {
        for (const int64_t N : {1024, 2048}) {
#ifdef __ARM_FEATURE_MATMUL_INT8
            measure<Smmla>(N, t);
#endif
#ifdef __ARM_FEATURE_DOTPROD
            measure<Sdot>(N, t);
#endif
            measure<Smlal>(N, t);
        }
    }
}
