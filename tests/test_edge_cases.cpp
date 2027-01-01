#include "crtblas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static uint64_t dbl_bits(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static double bits_dbl(uint64_t u) {
    double x = 0.0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void cpu_ref_gemm(crtblas_layout_t layout, crtblas_trans_t ta, crtblas_trans_t tb,
                         int64_t M, int64_t N, int64_t K,
                         double alpha, const double *A, int64_t lda,
                         const double *B, int64_t ldb,
                         double beta, double *C, int64_t ldc) {
    bool rm = (layout == CRTBLAS_ROW_MAJOR);
    auto getA = [&](int64_t i, int64_t k) {
        if (rm) return (ta == CRTBLAS_NO_TRANS) ? A[i * lda + k] : A[k * lda + i];
        return (ta == CRTBLAS_NO_TRANS) ? A[k * lda + i] : A[i * lda + k];
    };
    auto getB = [&](int64_t k, int64_t j) {
        if (rm) return (tb == CRTBLAS_NO_TRANS) ? B[k * ldb + j] : B[j * ldb + k];
        return (tb == CRTBLAS_NO_TRANS) ? B[j * ldb + k] : B[k * ldb + j];
    };
    auto refC = [&](int64_t i, int64_t j) -> double & {
        return rm ? C[i * ldc + j] : C[j * ldc + i];
    };

    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double s = 0.0;
            if (alpha != 0.0) {
                for (int64_t k = 0; k < K; ++k) s += getA(i, k) * getB(k, j);
            }
            if (beta == 0.0) {
                refC(i, j) = (alpha == 0.0) ? 0.0 : (alpha * s);
            } else {
                refC(i, j) = (alpha == 0.0 ? 0.0 : alpha * s) + beta * refC(i, j);
            }
        }
    }
}

static int test_partial_tiles(crtblas_ctx_t *ctx) {
    std::mt19937_64 rng(101);
    std::uniform_int_distribution<int> idist(-10, 10);

    const int64_t dims[][3] = {
        {1, 1, 1}, {1, 17, 3}, {15, 16, 31},
        // Exercise all four INT32 row alignments with full and partial 16x16 tiles.
        {67, 52, 71}, {67, 53, 71}, {67, 54, 71}, {67, 55, 71}, {67, 59, 71},
        {16, 17, 32}, {17, 31, 33},
        {33, 63, 64}, {65, 127, 65}, {129, 131, 97}, {255, 257, 131}
    };
    for (const auto &d : dims) {
        int64_t M = d[0], N = d[1], K = d[2];
        std::vector<double> A(static_cast<size_t>(M * K));
        std::vector<double> B(static_cast<size_t>(K * N));
        std::vector<double> C_gpu(static_cast<size_t>(M * N), -999.0);
        std::vector<double> C_ref(static_cast<size_t>(M * N), -999.0);
        // Exact small integers -> GPU and CPU must match to 0 bits!
        for (auto &v : A) v = static_cast<double>(idist(rng));
        for (auto &v : B) v = static_cast<double>(idist(rng));

        cpu_ref_gemm(CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                     M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C_ref.data(), N);
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C_gpu.data(), N, nullptr);
        CHECK(rc == CRTBLAS_OK, "partial tile %lldx%lldx%lld failed rc=%d",
              (long long)M, (long long)N, (long long)K, (int)rc);
        for (size_t i = 0; i < C_gpu.size(); ++i) {
            CHECK(C_gpu[i] == C_ref[i], "partial tile %lldx%lldx%lld mismatch at %zu: gpu=%g ref=%g",
                  (long long)M, (long long)N, (long long)K, i, C_gpu[i], C_ref[i]);
        }
    }
    std::printf("  PASS partial/boundary tiles (1x1x1 .. 255x257x131, exact integer match)\n");
    return 0;
}

static int test_all_layouts_strides_and_canaries(crtblas_ctx_t *ctx) {
    std::mt19937_64 rng(202);
    std::uniform_int_distribution<int> idist(-7, 7);
    const int64_t M = 37, N = 29, K = 43;
    const double canary = bits_dbl(0x7FF80000DEADBEEFULL);

    for (crtblas_layout_t layout : {CRTBLAS_ROW_MAJOR, CRTBLAS_COL_MAJOR}) {
        for (crtblas_trans_t ta : {CRTBLAS_NO_TRANS, CRTBLAS_TRANS}) {
            for (crtblas_trans_t tb : {CRTBLAS_NO_TRANS, CRTBLAS_TRANS}) {
                bool rm = (layout == CRTBLAS_ROW_MAJOR);
                int64_t a_out = rm ? (ta == CRTBLAS_TRANS ? K : M) : (ta == CRTBLAS_TRANS ? M : K);
                int64_t a_in  = rm ? (ta == CRTBLAS_TRANS ? M : K) : (ta == CRTBLAS_TRANS ? K : M);
                int64_t b_out = rm ? (tb == CRTBLAS_TRANS ? N : K) : (tb == CRTBLAS_TRANS ? K : N);
                int64_t b_in  = rm ? (tb == CRTBLAS_TRANS ? K : N) : (tb == CRTBLAS_TRANS ? N : K);
                int64_t c_out = rm ? M : N;
                int64_t c_in  = rm ? N : M;

                int64_t lda = a_in + 11;
                int64_t ldb = b_in + 7;
                int64_t ldc = c_in + 13;

                std::vector<double> A(static_cast<size_t>(a_out * lda), canary);
                std::vector<double> B(static_cast<size_t>(b_out * ldb), canary);
                std::vector<double> C_gpu(static_cast<size_t>(c_out * ldc), canary);
                std::vector<double> C_ref(static_cast<size_t>(c_out * ldc), canary);

                for (int64_t i = 0; i < a_out; ++i)
                    for (int64_t j = 0; j < a_in; ++j) A[static_cast<size_t>(i * lda + j)] = idist(rng);
                for (int64_t i = 0; i < b_out; ++i)
                    for (int64_t j = 0; j < b_in; ++j) B[static_cast<size_t>(i * ldb + j)] = idist(rng);
                for (int64_t i = 0; i < c_out; ++i)
                    for (int64_t j = 0; j < c_in; ++j) {
                        double v = idist(rng);
                        C_gpu[static_cast<size_t>(i * ldc + j)] = v;
                        C_ref[static_cast<size_t>(i * ldc + j)] = v;
                    }

                cpu_ref_gemm(layout, ta, tb, M, N, K, -2.0, A.data(), lda, B.data(), ldb, 3.0, C_ref.data(), ldc);
                crtblas_status_t rc = crtblas_dgemm(
                    ctx, layout, ta, tb, M, N, K, -2.0, A.data(), lda, B.data(), ldb, 3.0, C_gpu.data(), ldc, nullptr);
                CHECK(rc == CRTBLAS_OK, "layout=%d ta=%d tb=%d failed rc=%d", (int)layout, (int)ta, (int)tb, (int)rc);

                for (int64_t i = 0; i < c_out; ++i) {
                    for (int64_t j = 0; j < ldc; ++j) {
                        size_t idx = static_cast<size_t>(i * ldc + j);
                        if (j < c_in) {
                            CHECK(C_gpu[idx] == C_ref[idx], "layout=%d ta=%d tb=%d mismatch at (%lld,%lld): %g vs %g",
                                  (int)layout, (int)ta, (int)tb, (long long)i, (long long)j, C_gpu[idx], C_ref[idx]);
                        } else {
                            CHECK(dbl_bits(C_gpu[idx]) == dbl_bits(canary), "canary overwritten at (%lld,%lld)",
                                  (long long)i, (long long)j);
                        }
                    }
                }
            }
        }
    }
    std::printf("  PASS all 8 (layout x transA x transB) with non-contiguous strides & canaries\n");
    return 0;
}

static int test_subnormals_extremes_and_specials(crtblas_ctx_t *ctx) {
    // 1. Subnormal inputs (min subnormal 2^-1074, max subnormal, extreme 1e300 * 1e-300, overflow -> Inf)
    {
        double min_sub = bits_dbl(1ULL);                   // 2^-1074
        double max_sub = bits_dbl(0x000FFFFFFFFFFFFFULL);  // (2^52 - 1) * 2^-1074
        double big     = std::ldexp(1.0, 1000);            // 2^1000
        double tiny    = std::ldexp(1.0, -1000);           // 2^-1000

        // 4x1 * 1x4 outer product -> exact single-term products covering subnormals, extremes, overflow, underflow
        double A[4] = {min_sub, max_sub, big, -big};
        double B[4] = {4.0, 0.5, tiny, big};
        double C[16] = {};
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            4, 4, 1, 1.0, A, 1, B, 4, 0.0, C, 4, nullptr);
        CHECK(rc == CRTBLAS_OK, "subnormal/extreme outer product failed rc=%d", (int)rc);

        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double expected = A[i] * B[j];
                double got = C[i * 4 + j];
                if (expected == 0.0) {
                    CHECK(got == 0.0, "expected 0 at (%d,%d), got %g", i, j, got);
                } else {
                    CHECK(dbl_bits(got) == dbl_bits(expected),
                          "bit mismatch at (%d,%d): got=0x%016llx (%g) exp=0x%016llx (%g)",
                          i, j, (unsigned long long)dbl_bits(got), got,
                          (unsigned long long)dbl_bits(expected), expected);
                }
            }
        }
    }

    // 2. Subnormal midpoint single-step RNE test (catches double-rounding bugs!)
    // Construct a dot product whose exact sum is a subnormal midpoint + 1 ULP below:
    // A = [2^-537, 2^-588, 2^-589], B = [2^-537, 2^-537, 2^-537]
    // Product = 2^-1074 + 2^-1125 + 2^-1126 -> wait: even simpler, test exact rounding of
    // (2^52 + 2^1 + 1) * 2^-1076 = (2^50 + 0.75) * 2^-1074 -> rounds to 2^50 + 1 (0x0004000000000001)
    // vs (2^52 + 2^1 + 0) * 2^-1076 = (2^50 + 0.50) * 2^-1074 -> ties to even 2^50 (0x0004000000000000)
    // vs (2^52 + 2^3 + 2^1 + 1) * 2^-1076 -> tests hb=55 subnormal double-rounding case!
    {
        // Row 0: a0 = 1.0, a1 = 2^-55 (shifted into bit 1 of 56-bit mag!), a2 = 2^-55
        // Wait: with P=56, row_exp=1: a = 1.0 => mag = 2^55.
        // Choose b = [2^-1026, 2^-1079? No, B has its own scale!]
        // Row 0 of A: [2^0, 2^-53, 2^-54] (max=2^0, P=56 -> mags = 2^55, 2^2, 2^1)
        // Col 0 of B: [2^-1026, 2^-1026, 0] -> exact dot = (2^0 + 2^-53) * 2^-1026 = 2^-1026 + 2^-1079
        //   Wait: 2^-1026 = 2^48 * 2^-1074. Adding 2^-1075 + 2^-1076 is 0.75 ULP of subnormal!
        // Let's do: A[0] = [1.0, 2^-49, 2^-50], B[:,0] = [2^-1026, 2^-1026, 2^-1026]
        // Exact sum = 2^-1026 + 2^-1075 + 2^-1076 = (2^48 + 0.75) * 2^-1074 -> MUST round UP to 2^48 + 1!
        // Double rounding would first keep 1.0 + 2^-49 + 2^-50 in 53 bits, fine — to trigger double rounding
        // at 53->52 bits, pick A[1] = [1.0 + 2^-52, 2^-53, 0], B[:,1] = [2^-1023, 2^-1023, 0]:
        // Exact sum = (1 + 2^-52 + 2^-53) * 2^-1023 = (2^51 + 2^-1 + 2^-2) * 2^-1074? Wait:
        // 2^-1023 = 2^51 * 2^-1074.
        // 2^-52 * 2^-1023 = 2^-1075 = 0.5 * 2^-1074 (exact tie!).
        // 2^-53 * 2^-1023 = 2^-1076 = 0.25 * 2^-1074!
        // If you first round (1 + 2^-52 + 2^-53) to 53 bits, (2^52 + 1 + 0.5) rounds to even -> (2^52 + 2)!!
        // Then shifting right by 1 gives 2^51 + 1 (same here).
        // Now make bit 0 of 53-bit EVEN, and bit -1 = 0, bit -2 = 1? Better:
        // Value = (2^52 + 2^0) * 2^-1075 - 2^-1078? Let's test (2^51 + 0.5 - 2^-4) * 2^-1074:
        // Exact = (2^51 + 2^-1 - 2^-4) * 2^-1074 = (2^55 + 2^3 - 1) * 2^-1078!
        // Wait: if first rounded to 53 bits (dropping 3 bits: 2^3 - 1 = 0b0111 -> > 0.5*2^3? 7 > 4 -> rounds UP to 2^52 + 1!),
        // then shifted right by 1 to subnormal: (2^52 + 1)/2 = 2^51 + 0.5 -> rounds to EVEN 2^51!
        // Wait: reverse it: (2^55 + 2^2 + 1) * 2^-1078:
        //   2^55 + 5 = 2^52 * 8 + 5.
        //   Exact in units of 2^-1074 (div by 16): 2^51 + 5/16 = 2^51 + 0.3125 -> MUST round DOWN to 2^51 (0x0008000000000000)!
        //   With double-rounding (first round div by 8 to 53 bits): 2^52 + 5/8 -> rounds UP to 2^52 + 1!
        //   Wait: (2^52 + 1) / 2 = 2^51 + 0.5 -> ties to even 2^51.
        //   Now make it odd: (2^55 + 2^4 + 2^2 + 1) * 2^-1078 = (2^51 + 1 + 5/16) * 2^-1074:
        //     Exact single-step: 2^51 + 1 + 0.3125 -> MUST round DOWN to 2^51 + 1 (0x0008000000000001)!
        //     Double-rounding: first div by 8 -> 2^52 + 2 + 5/8 -> rounds UP to 2^52 + 3!
        //     Then div by 2 -> 2^51 + 1.5 -> ties to even -> 2^51 + 2 (0x0008000000000002)!! WRONG!!
        double A[3] = {std::ldexp(1.0, 0) + std::ldexp(1.0, -51), std::ldexp(1.0, -53), std::ldexp(1.0, -55)};
        double B[3] = {std::ldexp(1.0, -1023), std::ldexp(1.0, -1023), std::ldexp(1.0, -1023)};
        double C[1] = {0.0};
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 3, 1.0, A, 3, B, 1, 0.0, C, 1, nullptr);
        CHECK(rc == CRTBLAS_OK, "subnormal RNE test failed rc=%d", (int)rc);
        uint64_t expected_bits = 0x0008000000000001ULL; // 2^51 + 1
        CHECK(dbl_bits(C[0]) == expected_bits,
              "SUBNORMAL DOUBLE-ROUNDING DETECTED! got=0x%016llx expected=0x%016llx",
              (unsigned long long)dbl_bits(C[0]), (unsigned long long)expected_bits);
    }

    // 3. alpha == 0.0 with overflowing A*B, and beta == 0.0 with NaN in input C, and non-finite alpha/beta
    {
        double A[4] = {1e300, 1e300, 1e300, 1e300};
        double B[4] = {1e300, 1e300, 1e300, 1e300};
        double C[4] = {std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0, 4.0};
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 2, 2, 0.0, A, 2, B, 2, 0.0, C, 2, nullptr);
        CHECK(rc == CRTBLAS_OK, "alpha=0 beta=0 failed");
        for (int i = 0; i < 4; ++i) CHECK(C[i] == 0.0, "alpha=0 beta=0 left C[%d]=%g", i, C[i]);

        // beta == 0.0 with NaN in input C and alpha == 1.0
        double A2[4] = {1.0, 2.0, 3.0, 4.0};
        double B2[4] = {1.0, 0.0, 0.0, 1.0};
        C[0] = std::numeric_limits<double>::quiet_NaN();
        C[1] = std::numeric_limits<double>::infinity();
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 2, 2, 1.0, A2, 2, B2, 2, 0.0, C, 2, nullptr);
        CHECK(rc == CRTBLAS_OK && C[0] == 1.0 && C[1] == 2.0 && C[2] == 3.0 && C[3] == 4.0,
              "beta=0 NaN overwrite failed");

        // NaN in alpha -> CRTBLAS_ERR_FALLBACK, C untouched
        double C_keep = C[0];
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 2, 2, std::numeric_limits<double>::quiet_NaN(), A2, 2, B2, 2, 1.0, C, 2, nullptr);
        CHECK(rc == CRTBLAS_ERR_FALLBACK && C[0] == C_keep, "non-finite alpha fallback failed");

        // Aliasing: A == B == C
        double M_alias[4] = {1.0, 2.0, 3.0, 4.0};
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 2, 2, 1.0, M_alias, 2, M_alias, 2, 0.0, M_alias, 2, nullptr);
        CHECK(rc == CRTBLAS_OK && M_alias[0] == 7.0 && M_alias[1] == 10.0 &&
              M_alias[2] == 15.0 && M_alias[3] == 22.0, "aliasing A==B==C failed");
    }

    // 4. Limit guard: K=131072 must cleanly return CRTBLAS_ERR_FALLBACK
    {
        double dummy = 1.0;
        crtblas_status_t rc_k = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 131072, 1.0, &dummy, 131072, &dummy, 1, 0.0, &dummy, 1, nullptr);
        CHECK(rc_k == CRTBLAS_ERR_FALLBACK, "K=131072 should return FALLBACK, got %d", (int)rc_k);
    }

    // 5. Large-K boundary accuracy (K=2048 P=56, K=2049 P=55, K=8193 P=54)
    {
        for (int64_t K : {2048LL, 2049LL, 8193LL}) {
            std::vector<double> A(static_cast<size_t>(4 * K), 1.0);
            std::vector<double> B(static_cast<size_t>(K * 4), 1.0);
            for (int64_t k = 0; k < K; ++k) {
                A[static_cast<size_t>(k)] = (k % 2 == 0) ? 1.5 : -0.5;
                B[static_cast<size_t>(k * 4)] = 2.0;
            }
            double expected = 0.0;
            for (int64_t k = 0; k < K; ++k) expected += A[static_cast<size_t>(k)] * B[static_cast<size_t>(k * 4)];
            double C[16] = {};
            crtblas_status_t rc = crtblas_dgemm(
                ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
                4, 4, K, 1.0, A.data(), K, B.data(), 4, 0.0, C, 4, nullptr);
            CHECK(rc == CRTBLAS_OK && C[0] == expected,
                  "K=%lld mismatch: got=%g exp=%g", (long long)K, C[0], expected);
        }
    }

    // Last K with P=56. Inputs just below one push |S|/M near its maximum on both sides.
    {
        constexpr int K = 2048;
        const double x = std::nextafter(1.0, 0.0);
        std::vector<double> A(2 * K, x), B(K, x);
        std::fill(A.begin() + K, A.end(), -x);
        double C[2] = {};
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            2, 1, K, 1.0, A.data(), K, B.data(), 1, 0.0, C, 1, nullptr);
        const double expected = K - std::ldexp(double(K), -52);
        CHECK(rc == CRTBLAS_OK && C[0] == expected && C[1] == -expected,
              "FP64 CRT quotient near scale limit: rc=%d got %a, %a", (int)rc, C[0], C[1]);
    }

    // 6. Reviewer adversarial counterexamples & accuracy modes (FAST / ACCURATE / STRICT)
    {
        // A = [1, 2^-30 + 2^-56], B = [-2^-30, 1] -> exact math product = 2^-56
        double A_adv[2] = {1.0, std::ldexp(1.0, -30) + std::ldexp(1.0, -56)};
        double B_adv[2] = {-std::ldexp(1.0, -30), 1.0};
        double C_out[1] = {42.0};
        crtblas_timing_t t{};

        // FAST mode runs and honestly reports CRTBLAS_FLAG_TRUNCATED (0x4)
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
        crtblas_status_t rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, 1.0, A_adv, 2, B_adv, 1, 0.0, C_out, 1, &t);
        CHECK(rc == CRTBLAS_OK, "FAST mode should succeed");
        CHECK((t.flags & CRTBLAS_FLAG_TRUNCATED) != 0u, "FAST mode must report CRTBLAS_FLAG_TRUNCATED");

        // ACCURATE mode (adaptive spread = P-40 = 16 < 30) triggers fallback & leaves C untouched
        C_out[0] = 42.0;
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, 1.0, A_adv, 2, B_adv, 1, 0.0, C_out, 1, &t);
        CHECK(rc == CRTBLAS_ERR_FALLBACK && C_out[0] == 42.0,
              "ACCURATE mode must trigger fallback on spread=30 (rc=%d)", (int)rc);

        // STRICT mode (zero dropped input bits) triggers fallback & leaves C untouched
        C_out[0] = 42.0;
        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_STRICT);
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, 1.0, A_adv, 2, B_adv, 1, 0.0, C_out, 1, &t);
        CHECK(rc == CRTBLAS_ERR_FALLBACK && (t.flags & CRTBLAS_FLAG_TRUNCATED) != 0u && C_out[0] == 42.0,
              "STRICT mode must trigger fallback on truncated bit (rc=%d flags=0x%x)", (int)rc, t.flags);

        // Exact 3-bit headroom cliff at P=56:
        // spread=3: A = [1, 2^-3 + 2^-55], B = [-2^-3, 1] => exact 2^-55 in STRICT (0 dropped bits!)
        double A_ok[2] = {1.0, std::ldexp(1.0, -3) + std::ldexp(1.0, -55)};
        double B_ok[2] = {-std::ldexp(1.0, -3), 1.0};
        C_out[0] = 0.0;
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, 1.0, A_ok, 2, B_ok, 1, 0.0, C_out, 1, &t);
        CHECK(rc == CRTBLAS_OK && (t.flags & CRTBLAS_FLAG_TRUNCATED) == 0u &&
              C_out[0] == std::ldexp(1.0, -55),
              "STRICT within 3-bit headroom failed: rc=%d flags=0x%x C=%g", (int)rc, t.flags, C_out[0]);

        // spread=4: A = [1, 2^-4 + 2^-56], B = [-2^-4, 1] => bit 2^-56 drops at P=56 -> STRICT fallback!
        double A_cliff[2] = {1.0, std::ldexp(1.0, -4) + std::ldexp(1.0, -56)};
        double B_cliff[2] = {-std::ldexp(1.0, -4), 1.0};
        C_out[0] = 77.0;
        rc = crtblas_dgemm(
            ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
            1, 1, 2, 1.0, A_cliff, 2, B_cliff, 1, 0.0, C_out, 1, &t);
        CHECK(rc == CRTBLAS_ERR_FALLBACK && (t.flags & CRTBLAS_FLAG_TRUNCATED) != 0u && C_out[0] == 77.0,
              "STRICT spread=4 cliff must fallback: rc=%d flags=0x%x", (int)rc, t.flags);

        crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
    }

    // 7. ACCURATE accepts tiny entries that do not matter, and refuses them if they do
    {
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> mantissa(1.0, 2.0);
        const int64_t M = 5, N = 6;
        for (int64_t K : {40LL, 3000LL, 70000LL}) { // P = 56, 55, 53
            std::vector<double> A(static_cast<size_t>(M * K)), B(static_cast<size_t>(K * N));
            for (size_t i = 0; i < A.size(); ++i) {
                A[i] = (rng() % 2 ? 1 : -1) * mantissa(rng) * (i % 3 ? 1.0 : 0x1p-45);
            }
            for (double &x : B) x = (rng() % 2 ? 1 : -1) * mantissa(rng);
            auto run = [&](double *C, crtblas_timing_t *t) {
                std::fill(C, C + M * N, 42.0);
                return crtblas_dgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS, M, N, K,
                                     1.0, A.data(), K, B.data(), N, 0.0, C, N, t);
            };
            // The largest error of an element, relative to its sum |a||b|
            auto worst_error = [&](const double *C) {
                long double worst = 0.0L;
                for (int64_t i = 0; i < M; ++i) {
                    for (int64_t j = 0; j < N; ++j) {
                        long double sum = 0.0L, terms = 0.0L;
                        for (int64_t k = 0; k < K; ++k) {
                            long double x = static_cast<long double>(A[static_cast<size_t>(i * K + k)]) *
                                            B[static_cast<size_t>(k * N + j)];
                            sum += x;
                            terms += std::fabs(x);
                        }
                        worst = std::max(worst, std::fabs(C[i * N + j] - sum) / terms);
                    }
                }
                return worst;
            };
            double C[M * N];
            crtblas_timing_t t{};
            crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
            crtblas_status_t rc = run(C, &t);
            CHECK(rc == CRTBLAS_OK && (t.flags & CRTBLAS_FLAG_SPREAD) && !(t.flags & CRTBLAS_FLAG_INACCURATE),
                  "K=%lld: harmless spread refused (rc=%d flags=0x%x)", (long long)K, (int)rc, t.flags);
            CHECK(worst_error(C) <= 0x1p-38L, "K=%lld: error above the ACCURATE limit", (long long)K);

            // An explicit limit still refuses by spread alone
            crtblas_set_max_spread(ctx, 16);
            rc = run(C, &t);
            CHECK(rc == CRTBLAS_ERR_FALLBACK && C[0] == 42.0, "explicit max_spread ignored (rc=%d)", (int)rc);

            // Now c[0][0] adds only products of a large and a tiny entry
            for (int64_t k = 0; k < K; ++k) {
                A[static_cast<size_t>(k)] = mantissa(rng) * (k % 2 ? 1.0 : 0x1p-45);
                B[static_cast<size_t>(k * N)] = mantissa(rng) * (k % 2 ? 0x1p-45 : 1.0);
            }
            crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_ACCURATE);
            rc = run(C, &t);
            CHECK(rc == CRTBLAS_ERR_FALLBACK && (t.flags & CRTBLAS_FLAG_INACCURATE) && C[0] == 42.0,
                  "K=%lld: harmful spread accepted (rc=%d flags=0x%x)", (long long)K, (int)rc, t.flags);
            crtblas_set_accuracy(ctx, CRTBLAS_ACCURACY_FAST);
            rc = run(C, &t);
            CHECK(rc == CRTBLAS_OK && worst_error(C) > 0x1p-38L, "K=%lld: the refused case is harmless", (long long)K);
        }
    }

    std::printf("  PASS subnormals (incl. single-step RNE), extremes, alpha/beta/NaN, aliasing, limit guard, large-K, accuracy modes, ACCURATE error check\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *dev = (argc >= 2) ? argv[1] : "";
    crtblas_ctx_t *ctx = crtblas_create(dev);
    if (!ctx) {
        std::fprintf(stderr, "Failed to open device '%s'\n", dev);
        return 1;
    }
    const auto *info = crtblas_device_info(ctx);
    std::printf("=== Edge-Case Suite on [%u] %s (CoopMat=%d) ===\n",
                info->index, info->name, info->has_coop_matrix);

    if (test_partial_tiles(ctx) != 0 ||
        test_all_layouts_strides_and_canaries(ctx) != 0 ||
        test_subnormals_extremes_and_specials(ctx) != 0) {
        crtblas_destroy(ctx);
        return 1;
    }
    crtblas_destroy(ctx);
    std::printf("ALL EDGE-CASE TESTS PASS!\n");
    return 0;
}
