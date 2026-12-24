import math

import numpy as np

import crtblas

# The 16 x 16 Hilbert matrix, computed in FP128 from the start.
n = 16
i = np.arange(n).astype(crtblas.quad)
a = 1 / (i[:, None] + i + 1)

with crtblas.Device() as gpu:
    print("Device:", gpu.info.name)
    w, v = gpu.eigh(a)
    residual = np.abs(gpu.matmul(a, v) - v * w).max()

w64 = np.linalg.eigvalsh(a.astype(np.float64))
print("smallest eigenvalue, FP128:", w[0])
print("smallest eigenvalue, FP64: ", w64[0])

# The product of the eigenvalues is the determinant, which is exactly 1 / (a known integer).
factorials = [math.factorial(k) for k in range(2 * n)]
inverse_det = math.prod(factorials) // math.prod(factorials[:n]) ** 4
error = abs(np.prod(w) * np.array([str(inverse_det)], dtype=crtblas.quad)[0] - 1)
print("determinant, relative error:", float(error))
assert error < 1e-9 and residual < 1e-32
