// Times one residue channel of a matrix product on the CPU, with packed inputs, and checks the results exactly.
//
//   g++ -O3 -march=native -fopenmp cpu_channel.cpp -o cpu_channel
//
// -march selects the kernel: AVX-512 VNNI with 8-bit residues, else 13-bit residues with AVX2 (-march=haswell) or
// SSE2 (-march=x86-64). -DUSE_13_BITS selects 13-bit residues for AVX-512 VNNI too, and -DUSE_8_BITS the 8-bit moduli for
// AVX2 and SSE2. These have no fast instruction for INT8, so the residues are stored in 16 bits there.
// Set OMP_NUM_THREADS to the number of cores, not of hardware threads.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

// Assembly, because GCC 11 spills some of the sums to memory with intrinsics, which halves the speed.
// X(row, register of the left half, register of the right half)
#define ROWS_6(X) X(0, 0, 1) X(1, 2, 3) X(2, 4, 5) X(3, 6, 7) X(4, 8, 9) X(5, 10, 11)
#define ROWS_12(X) ROWS_6(X) X(6, 12, 13) X(7, 14, 15) X(8, 16, 17) X(9, 18, 19) X(10, 20, 21) X(11, 22, 23)

#ifdef __AVX512VNNI__
constexpr int MR = 12, NR = 32;
#define ROWS ROWS_12
#ifdef USE_13_BITS
#define NAME "AVX-512 VNNI, 13 bits"
#define DOT "vpdpwssd"
#else
#define NAME "AVX-512 VNNI, 8 bits"
#define DOT "vpdpbusd"
#define BYTES
#endif
#define ZERO(i, l, r) "vpxord %%zmm" #l ", %%zmm" #l ", %%zmm" #l "\n vpxord %%zmm" #r ", %%zmm" #r ", %%zmm" #r "\n"
#define LOAD "vmovdqu64 (%[b]), %%zmm30\n vmovdqu64 64(%[b]), %%zmm31\n"
#define MULTIPLY(i, l, r) "vpbroadcastd 4*" #i "(%[a]), %%zmm29\n" \
    DOT " %%zmm29, %%zmm30, %%zmm" #l "\n" DOT " %%zmm29, %%zmm31, %%zmm" #r "\n"
#define STORE(i, l, r) "vmovdqu64 %%zmm" #l ", 128*" #i "(%[t])\n vmovdqu64 %%zmm" #r ", 128*" #i "+64(%[t])\n"
#define CLOBBERS "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", \
    "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", \
    "zmm29", "zmm30", "zmm31"
#elif defined(__AVX2__)
constexpr int MR = 6, NR = 16;
#define ROWS ROWS_6
#ifdef USE_8_BITS
#define NAME "AVX2, 8 bits"
#else
#define NAME "AVX2, 13 bits"
#endif
#define ZERO(i, l, r) "vpxor %%ymm" #l ", %%ymm" #l ", %%ymm" #l "\n vpxor %%ymm" #r ", %%ymm" #r ", %%ymm" #r "\n"
#define LOAD "vmovdqu (%[b]), %%ymm12\n vmovdqu 32(%[b]), %%ymm13\n"
#define MULTIPLY(i, l, r) "vpbroadcastd 4*" #i "(%[a]), %%ymm14\n" \
    "vpmaddwd %%ymm14, %%ymm12, %%ymm15\n vpaddd %%ymm15, %%ymm" #l ", %%ymm" #l "\n" \
    "vpmaddwd %%ymm14, %%ymm13, %%ymm15\n vpaddd %%ymm15, %%ymm" #r ", %%ymm" #r "\n"
#define STORE(i, l, r) "vmovdqu %%ymm" #l ", 64*" #i "(%[t])\n vmovdqu %%ymm" #r ", 64*" #i "+32(%[t])\n"
#define CLOBBERS "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", \
    "ymm12", "ymm13", "ymm14", "ymm15"
#else
constexpr int MR = 6, NR = 8;
#define ROWS ROWS_6
#ifdef USE_8_BITS
#define NAME "SSE2, 8 bits"
#else
#define NAME "SSE2, 13 bits"
#endif
#define ZERO(i, l, r) "pxor %%xmm" #l ", %%xmm" #l "\n pxor %%xmm" #r ", %%xmm" #r "\n"
#define LOAD "movdqu (%[b]), %%xmm12\n movdqu 16(%[b]), %%xmm13\n"
#define MULTIPLY(i, l, r) "movd 4*" #i "(%[a]), %%xmm14\n pshufd $0, %%xmm14, %%xmm14\n movdqa %%xmm14, %%xmm15\n" \
    "pmaddwd %%xmm12, %%xmm14\n paddd %%xmm14, %%xmm" #l "\n pmaddwd %%xmm13, %%xmm15\n paddd %%xmm15, %%xmm" #r "\n"
#define STORE(i, l, r) "movdqu %%xmm" #l ", 32*" #i "(%[t])\n movdqu %%xmm" #r ", 32*" #i "+16(%[t])\n"
#define CLOBBERS "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", \
    "xmm12", "xmm13", "xmm14", "xmm15"
#endif

#ifdef BYTES
// Signed residues of A times unsigned residues of B: the sums fit in 32 bits up to K = 65,793.
using ElementA = int8_t;
using ElementB = uint8_t;
constexpr int MODULUS = 251, CHANNELS = 34, KC = 512, FIRST_B = 0;
#elif defined(USE_8_BITS)
using ElementA = int16_t;
using ElementB = int16_t;
constexpr int MODULUS = 251, CHANNELS = 34, KC = 512, FIRST_B = -(MODULUS / 2);
#else
// Signed residues below 2^12: 128 products fit in 32 bits, then the sums must be reduced.
using ElementA = int16_t;
using ElementB = int16_t;
constexpr int MODULUS = 8191, CHANNELS = 20, KC = 128, FIRST_B = -(MODULUS / 2);
#endif
constexpr int GROUP = 4 / sizeof(ElementA); // products that one instruction adds up in each 32-bit lane

// t = A * B for a panel of MR rows and one of NR columns, over KC products
static void kernel(const ElementA *a, const ElementB *b, int32_t *t) {
    int64_t n = KC / GROUP;
    asm volatile(
        ROWS(ZERO)
        "1:\n" LOAD ROWS(MULTIPLY)
        "add %[step_a], %[a]\n add %[step_b], %[b]\n dec %[n]\n jnz 1b\n"
        ROWS(STORE)
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n)
        : [t] "r"(t), [step_a] "i"(4 * MR), [step_b] "i"(4 * NR)
        : "cc", "memory", CLOBBERS);
}

// Adds the sums, or for 13 bits a small number with the same remainder. The compiler vectorizes this.
static void add(const int32_t *t, int32_t *sum) {
    for (int i = 0; i < MR * NR; ++i) {
#if defined(BYTES) || defined(USE_8_BITS)
        sum[i] += t[i];
#else
        const float round = 12582912.0f; // 1.5 * 2^23
        const float quotient = (float(t[i]) * (1.0f / MODULUS) + round) - round;
        sum[i] += t[i] - int32_t(quotient) * MODULUS;
#endif
    }
}

int main() {
    std::mt19937 rng(1);
    for (const int64_t N : {1024, 2048}) {
        const int64_t K = N, panels_a = (N + MR - 1) / MR, panels_b = N / NR, M = panels_a * MR, blocks = K / KC;
        // Order of A: [block of KC products][panel][group][row][product in the group], and the same for B
        std::vector<ElementA> A(M * K);
        std::vector<ElementB> B(N * K);
        std::vector<int32_t> C(M * N);
        for (ElementA &x : A) x = ElementA(int(rng() % MODULUS) - MODULUS / 2);
        for (ElementB &x : B) x = ElementB(int(rng() % MODULUS) + FIRST_B);

        auto multiply = [&] {
#pragma omp parallel
            {
                std::vector<int32_t> sum(M * NR), t(MR * NR); // compact, because rows of C are too far apart
#pragma omp for schedule(static)
                for (int64_t j = 0; j < panels_b; ++j) {
                    std::fill(sum.begin(), sum.end(), 0);
                    for (int64_t q = 0; q < blocks; ++q) {
                        for (int64_t i = 0; i < panels_a; ++i) {
                            kernel(&A[(q * panels_a + i) * MR * KC], &B[(q * panels_b + j) * NR * KC], t.data());
                            add(t.data(), &sum[i * MR * NR]);
                        }
                    }
                    for (int64_t i = 0; i < M; ++i) std::copy_n(&sum[i * NR], NR, &C[i * N + j * NR]);
                }
            }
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
            const int64_t row = rng() % M, col = rng() % N;
            int64_t x = 0;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t q = k / KC, g = k % KC / GROUP, l = k % GROUP;
                x += int64_t(A[(q * panels_a + row / MR) * MR * KC + (g * MR + row % MR) * GROUP + l]) *
                     B[(q * panels_b + col / NR) * NR * KC + (g * NR + col % NR) * GROUP + l];
            }
            wrong += (x - C[row * N + col]) % MODULUS != 0;
        }
        std::sort(ms.begin(), ms.end());
        const double median = ms[ms.size() / 2], products = double(M) * double(N) * double(K);
        std::printf("%s, N = %d, %d threads: %.2f ms per channel = %.2f TMAC/s. "
                    "%d channels: %.0f FP128 GFLOPS for this step alone (%d of 300 wrong)\n",
                    NAME, int(N), omp_get_max_threads(), median, products / median * 1e-9, CHANNELS,
                    2 * products / (CHANNELS * median) * 1e-6, wrong);
    }
}
