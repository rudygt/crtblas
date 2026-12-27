"""Design a low-pass filter once in FP128 and use the coefficients in FP64.

Run with Python, crtblas, NumPy and SciPy. Compare two ways of minimizing the
same integrated squared error. The transition band has no target response.
All frequencies are fractions of Nyquist. Both band edges are exact in FP64.
"""

import numpy as np
from scipy import linalg, signal, special

import crtblas

TAPS = 511
PASS, STOP = 7 / 32, 9 / 32  # guard band around 1/4 for decimation by four
ORDER = TAPS // 2


def moments(edge):
    """Integrals of cos(pi*k*f) from zero to edge, including k = 0."""
    pi = np.array("3.141592653589793238462643383279502884", dtype=crtblas.quad)
    z = pi * np.arange(1, TAPS).astype(crtblas.quad)
    return np.concatenate([np.array([edge], dtype=crtblas.quad), np.sin(edge * z) / z])


def symmetric(c):
    """Convert cosine amplitudes to the taps of a symmetric FIR filter."""
    return np.r_[c[:0:-1] / 2, c[0], c[1:] / 2]


def design(gpu):
    # Integrate the products of cosine basis functions using
    # 2 cos(x) cos(y) = cos(x-y) + cos(x+y). Construct in quad from the start.
    b = moments(PASS)
    w = b - moments(STOP)
    w[0] += 1  # integral over [0, 1] vanishes for every nonzero harmonic
    k = np.arange(ORDER + 1)
    gram = (w[abs(k[:, None] - k)] + w[k[:, None] + k]) / 2
    return symmetric(gpu.solve(gram, b[: ORDER + 1]).astype(np.float64))


def direct_qr():
    # Independent FP64 check. Sample both bands by Gauss-Legendre quadrature
    # and solve by pivoted QR without forming the Gram matrix.
    x, w = special.roots_legendre(512)
    f = np.r_[PASS * (1 + x) / 2, STOP + (1 - STOP) * (1 + x) / 2]
    scale = np.sqrt(np.r_[w * PASS / 2, w * (1 - STOP) / 2])
    basis = np.cos(np.pi * f[:, None] * np.arange(ORDER + 1))
    c, _, _, _ = linalg.lstsq(scale[:, None] * basis, scale * (f <= PASS), lapack_driver="gelsy")
    return symmetric(c)


def report(name, taps):
    # Evaluate every design in FP64, including the one with FP32 coefficients.
    n = 2**19
    gain = abs(np.fft.rfft(taps.astype(np.float64), n))
    ripple = abs(gain[: int(PASS * n / 2) + 1] - 1).max()
    leakage = gain[int(STOP * n / 2) :].max()
    print(f"{name:24} {20*np.log10(ripple):10.1f} {20*np.log10(leakage):12.1f} {20*np.log10(gain.max()):11.2f}")


if __name__ == "__main__":
    with crtblas.Device() as device:
        print("Device:", device.info.name)
        taps = design(device)
    print("Sampled peaks in dB relative to unity. Lower errors are better.")
    print("Design                   Pass error    Stop gain    Max gain")
    report("SciPy firls", signal.firls(TAPS, [0, PASS, STOP, 1], [1, 1, 0, 0], fs=2))
    report("Direct QR (FP64)", direct_qr())
    report("crtblas to FP64", taps)
    report("crtblas to FP32", taps.astype(np.float32))
