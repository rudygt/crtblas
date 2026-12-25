// Compares soft_quad.hpp with GCC's __float128 in 60 million cases, bit by bit. On x86-64:
//
//   g++ -O2 -std=c++17 soft_quad_check.cpp -o soft_quad_check && ./soft_quad_check
#include <cstdio>
#include <random>
#include <utility>
#include "soft_quad.hpp"
int main() {
    std::mt19937_64 rng(5);
    long bad[3] = {}, special = 0, subnormal = 0;
    const long COUNT = 60'000'000;
    auto random_quad = [&](int near) {
        soft_quad q;
        const uint64_t kind = rng() % 16;
        q.lo = rng(); q.hi = rng();
        if (kind < 6) q.hi = (q.hi & 0x8000FFFFFFFFFFFFull) | uint64_t((near + int(rng() % 240) - 120) & 0x7FFF) << 48; // similar sizes
        if (kind == 6) q.hi &= 0x8000FFFFFFFFFFFFull;                                  // subnormal
        if (kind == 7) { q.hi &= 0x8000000000000000ull; q.lo = rng() % 4; }            // zero and the smallest numbers
        if (kind == 8) { q.hi |= 0x7FFF000000000000ull; if (rng() & 1) { q.hi &= 0xFFFF000000000000ull; q.lo = 0; } } // NaN, infinity
        if (kind == 9) { q.lo = 0; q.hi &= 0xFFFFFFFF00000000ull; }                    // few bits: ties
        if (kind == 10) q.lo |= ~0ull << (rng() % 64);                                  // long carries
        return q;
    };
    for (long i = 0; i < COUNT; ++i) {
        const int near = int(rng() % 4 == 0 ? rng() % 300 : rng() % 3 == 0 ? 0x7FFE - rng() % 300 : 8000 + rng() % 16000);
        const soft_quad a = random_quad(near), b = random_quad(rng() % 2 ? near : 16383 * 2 - near);
        __float128 x, y;
        std::memcpy(&x, &a, 16); std::memcpy(&y, &b, 16);
        const __float128 p = x * y, s = x + y;
        const soft_quad ps = a * b, ss = a + b;
        soft_quad pe, se;
        std::memcpy(static_cast<void *>(&pe), &p, 16); std::memcpy(static_cast<void *>(&se), &s, 16);
        auto same = [](const soft_quad &g, const soft_quad &e) { return e.is_nan() ? g.is_nan() : g.lo == e.lo && g.hi == e.hi; };
        bad[0] += !same(ps, pe);
        bad[1] += !same(ss, se);
        special += pe.is_nan() || pe.is_inf() || se.is_nan() || se.is_inf();
        subnormal += (!pe.biased() && !pe.is_zero()) || (!se.biased() && !se.is_zero());
        double d;
        const uint64_t bits = i % 7 ? rng() : rng() & 0x800FFFFFFFFFFFFFull;
        std::memcpy(&d, &bits, 8);
        const __float128 w = d;
        soft_quad we;
        std::memcpy(static_cast<void *>(&we), &w, 16);
        bad[2] += !same(soft_quad(d), we);
    }
    std::printf("%ld cases (%ld with infinity or NaN, %ld subnormal): %ld products, %ld sums and %ld conversions differ from __float128\n",
                COUNT, special, subnormal, bad[0], bad[1], bad[2]);
    return bad[0] || bad[1] || bad[2];
}
