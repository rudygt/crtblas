// IEEE binary128 numbers for compilers without __float128, such as Apple's. Only what crtblas needs: conversion from
// double, multiply and add, correctly rounded (to nearest, ties to even). soft_quad_check.cpp compares it with GCC.
#pragma once
#include <cstdint>
#include <cstring>
#include <utility>

struct soft_quad {
    using u64 = uint64_t;
    using u128 = unsigned __int128;
    u64 lo = 0, hi = 0;

    soft_quad() = default;
    soft_quad(double x) {
        u64 b;
        std::memcpy(&b, &x, 8);
        const u64 sign = b >> 63 << 63;
        u64 m = b & 0xFFFFFFFFFFFFFull;
        int e = int(b >> 52 & 0x7FF);
        if (e == 0x7FF) { hi = sign | 0x7FFFull << 48 | m >> 4; lo = m << 60; return; }
        if (e == 0 && m == 0) { hi = sign; return; }
        if (e == 0) { e = 1; while (!(m >> 52)) { m <<= 1; --e; } m &= 0xFFFFFFFFFFFFFull; } // subnormal double
        hi = sign | u64(e - 1023 + 16383) << 48 | m >> 4;
        lo = m << 60;
    }

    static soft_quad make(u64 sign, u64 exponent, u128 m) {
        soft_quad r;
        r.lo = u64(m);
        r.hi = sign << 63 | ((exponent << 48) + u64(m >> 64)); // a carry out of the mantissa raises the exponent
        return r;
    }
    u64 sign() const { return hi >> 63; }
    int biased() const { return int(hi >> 48 & 0x7FFF); }
    u128 fraction() const { return u128(hi & 0xFFFFFFFFFFFFull) << 64 | lo; }
    bool is_nan() const { return biased() == 0x7FFF && fraction() != 0; }
    bool is_inf() const { return biased() == 0x7FFF && fraction() == 0; }
    bool is_zero() const { return !(hi << 1 | lo); }
    static soft_quad nan() { return make(0, 0x7FFF, u128(1) << 111); }
    // A signaling NaN becomes quiet, and the payload stays, as in libgcc
    soft_quad quiet() const { soft_quad r = *this; r.hi |= 1ull << 47; return r; }

    // m * 2^(e - 3), where m has 116 bits (113, two more, and one that is set if anything below them is not zero)
    static soft_quad round(u64 sign, int e, u128 m) {
        if (e <= 0) { // subnormal result
            const int shift = 1 - e;
            m = shift > 116 ? u128(m != 0) : m >> shift | u128((m & ((u128(1) << shift) - 1)) != 0);
            e = 1;
        }
        const unsigned rest = unsigned(m) & 7;
        m >>= 3;
        if (rest > 4 || (rest == 4 && (m & 1))) ++m;
        const u128 one = u128(1) << 112;
        if (m >= one << 1) { m >>= 1; ++e; }
        if (e >= 0x7FFF) return make(sign, 0x7FFF, 0);
        return m >= one ? make(sign, u64(e), m - one) : make(sign, 0, m);
    }

    // Mantissa with 113 bits, also for subnormal numbers
    static u128 normal(const soft_quad &x, int &e) {
        u128 m = x.fraction();
        e = x.biased();
        if (e) return m | u128(1) << 112;
        for (e = 1; !(m >> 112); --e) m <<= 1;
        return m;
    }

    friend soft_quad operator*(const soft_quad &a, const soft_quad &b) {
        const u64 s = a.sign() ^ b.sign();
        if (a.is_nan()) return a.quiet();
        if (b.is_nan()) return b.quiet();
        if (a.is_inf() || b.is_inf()) return a.is_zero() || b.is_zero() ? nan() : make(s, 0x7FFF, 0);
        if (a.is_zero() || b.is_zero()) return make(s, 0, 0);
        int ea, eb;
        const u128 x = normal(a, ea), y = normal(b, eb);
        const u128 x0 = u64(x), x1 = x >> 64, y0 = u64(y), y1 = y >> 64;
        const u128 low = x0 * y0, middle = x1 * y0 + (low >> 64), other = x0 * y1 + u64(middle);
        u128 high = x1 * y1 + (middle >> 64) + (other >> 64); // bits 128 to 225 of the product
        const u128 rest = other << 64 | u64(low);             // bits 0 to 127
        int e = ea + eb - 16383;
        // The product has 225 or 226 bits. Keep the upper 116.
        const int drop = high >> 97 ? 110 : 109;
        e += drop == 110;
        high = high << (128 - drop) | rest >> drop | u128((rest & ((u128(1) << drop) - 1)) != 0);
        return round(s, e, high);
    }

    friend soft_quad operator+(soft_quad a, soft_quad b) {
        if (a.is_nan()) return a.quiet();
        if (b.is_nan()) return b.quiet();
        if (a.is_inf()) return b.is_inf() && a.sign() != b.sign() ? nan() : a;
        if (b.is_inf()) return b;
        if (a.is_zero() && b.is_zero()) return make(a.sign() & b.sign(), 0, 0);
        if (a.is_zero()) return b;
        if (b.is_zero()) return a;
        int ea, eb;
        u128 x = normal(a, ea) << 3, y = normal(b, eb) << 3;
        if (ea < eb || (ea == eb && x < y)) { std::swap(a, b); std::swap(x, y); std::swap(ea, eb); }
        const int shift = ea - eb;
        if (shift > 115) y = 1;
        else if (shift) y = y >> shift | u128((y & ((u128(1) << shift) - 1)) != 0);
        if (a.sign() == b.sign()) {
            x += y;
            if (x >> 116) { x = x >> 1 | (x & 1); ++ea; }
        } else {
            x -= y;
            if (!x) return make(0, 0, 0);
            while (!(x >> 115)) { x <<= 1; --ea; }
        }
        return round(a.sign(), ea, x);
    }
    soft_quad &operator+=(const soft_quad &b) { return *this = *this + b; }
    soft_quad &operator*=(const soft_quad &b) { return *this = *this * b; }
};
