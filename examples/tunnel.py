"""Quantum tunnelling in a double well: an energy gap of 1.5e-23 that FP64 cannot see.

Usage: tunnel.py [N]
"""

import sys
import time

import numpy as np

import crtblas

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
quad = crtblas.quad
g, pi = np.array(["0.003", "3.141592653589793238462643383279502884"], dtype=quad)

# H = p^2/2 + x^2 (1 - sqrt(g) x)^2 / 2 in a dense sinc-DVR basis (Colbert and Miller 1992).
low, high = -11, 1 / np.sqrt(g) + 11
h = (high - low) / (n - 1)
k = np.arange(n)
x = low + h * k.astype(quad)
d = (k[:, None] - k).astype(quad)
np.fill_diagonal(d, 1)
H = np.where((k[:, None] - k) % 2 == 0, 1, -1).astype(quad) / (h * d) ** 2
np.fill_diagonal(H, pi**2 / (6 * h**2) + (x * (1 - np.sqrt(g) * x)) ** 2 / 2)

with crtblas.Device() as gpu:
    print("Device:", gpu.info.name)
    start = time.perf_counter()
    w, _ = gpu.eigh(H)
    print(f"eigh of a dense {n} x {n} matrix: {time.perf_counter() - start:.2f} s")

# One-instanton expansion through g^8 (Zinn-Justin and Jentschura, quant-ph/0501137, eq. 8.13a).
numerators = "71 6299 2691107 2125346615 509978166739 846134074443319 262352915454007369 717976540715437267525"
denominators = "12 288 10368 497664 5971968 429981696 5159780352 495338913792"
c = np.array(numerators.split(), dtype=quad) / np.array(denominators.split(), dtype=quad)
theory = 2 * np.exp(-1 / (6 * g)) / np.sqrt(pi * g) * (1 - np.sum(c * g ** np.arange(1, 9).astype(quad)))

w64 = np.linalg.eigvalsh(H.astype(np.float64))
gap = w[1] - w[0]
print("gap, FP128: ", gap)
print("gap, theory:", theory)
print("gap, FP64:  ", w64[1] - w64[0])
assert abs(gap / theory - 1) < 1e-8
