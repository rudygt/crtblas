// Simple steps on FP128 matrices for the solver of the Python package. NumPy does them on one core, and
// numpy-quaddtype 1.1.0 needs about 50 times as long for them on Windows as on Linux.

#include <cstdint>
#include <cstring>

namespace {

using quad = __float128;

template <class T>
T load(const char *p) {  // NumPy arrays may be unaligned
    T x;
    std::memcpy(&x, p, sizeof(T));
    return x;
}

template <class Out, class In, class F>
void each(int64_t rows, int64_t cols, const char *a, const int64_t *sa, const char *b, const int64_t *sb,
          char *out, F f) {
    for (int64_t i = 0; i < rows; ++i) {
        const char *x = a + i * sa[0], *y = b + i * sb[0];
        for (int64_t j = 0; j < cols; ++j, x += sa[1], y += sb[1], out += sizeof(Out)) {
            const Out z = f(load<In>(x), y);
            std::memcpy(out, &z, sizeof(Out));
        }
    }
}

}  // namespace

// Computes a rows x cols matrix from the matrices a and b, whose strides sa and sb are in bytes. The result
// is contiguous and must not overlap with them. Only the first three operations use b:
//   0: a + b    1: a - b    2: a * b    3: a, from FP64 to FP128    4: a, from FP128 to FP64
//   5: largest |a| of each row, so the result has only one column. It is NaN if the row contains a NaN.
extern "C" void crtblas_quad_op(int op, int64_t rows, int64_t cols, const char *a, const int64_t *sa, const char *b,
                                const int64_t *sb, char *out) {
    const auto each_pair = [&](auto f) {
        each<quad, quad>(rows, cols, a, sa, b, sb, out, [&](quad x, const char *y) { return f(x, load<quad>(y)); });
    };
    switch (op) {
    case 0: each_pair([](quad x, quad y) { return x + y; }); break;
    case 1: each_pair([](quad x, quad y) { return x - y; }); break;
    case 2: each_pair([](quad x, quad y) { return x * y; }); break;
    case 3: each<quad, double>(rows, cols, a, sa, a, sa, out, [](double x, const char *) { return quad(x); }); break;
    case 4: each<double, quad>(rows, cols, a, sa, a, sa, out, [](quad x, const char *) { return double(x); }); break;
    case 5:
        for (int64_t i = 0; i < rows; ++i) {
            unsigned __int128 largest = 0;  // without the sign, the bits have the same order as the numbers
            for (int64_t j = 0; j < cols; ++j) {
                const auto x = load<unsigned __int128>(a + i * sa[0] + j * sa[1]) << 1 >> 1;
                if (x > largest) largest = x;
            }
            std::memcpy(out + i * 16, &largest, 16);
        }
    }
}
