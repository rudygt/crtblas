# crtblas for Python (experimental)

`crtblas` multiplies matrices, solves linear systems and computes symmetric eigendecompositions in FP128
(IEEE binary128, about 34 digits) on the GPU, using ordinary NumPy arrays. It also offers FP64 products. The package
ships a PEP 561 `py.typed` marker. The interface may still change before 1.0.

## Install into a Python environment

```sh
uv add crtblas
# or: pip install crtblas
```

There are prebuilt packages for Linux and Windows on x86-64, for Python 3.12 or later. They need only a
GPU driver with Vulkan 1.3. On Linux, also install the Vulkan loader if it is missing (`libvulkan1` on
Debian and Ubuntu).

To install the development version, compile it. This works on Linux only:

```sh
sudo apt install build-essential glslang-tools libvulkan-dev

uv add "crtblas @ git+https://github.com/rudygt/crtblas"
# or, from a local checkout:
uv add --editable /path/to/crtblas
```

## Speed up existing programs

On Linux, `crtblas-run` runs a program with its large FP64 matrix products on the GPU, without changes to
the program. It works with NumPy, SciPy, PySCF and other programs that load their BLAS as a shared library:

```sh
crtblas-run -v python your_program.py
```

`-v` shows what runs on the GPU. See
[Accelerating existing programs](https://github.com/rudygt/crtblas/blob/main/docs/blas.md) for what to
expect and all settings.

## Quick start

Run [examples/quickstart.py](https://github.com/rudygt/crtblas/blob/main/examples/quickstart.py). In a checkout on Linux,
`uv run examples/quickstart.py` also builds the library and installs it into a local `.venv`:

```python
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
```

[examples/tunnel.py](https://github.com/rudygt/crtblas/blob/main/examples/tunnel.py) is a larger example: a quantum tunnelling gap of 1.5e-23
that FP64 cannot see, checked against theory.

[examples/scattering.py](https://github.com/rudygt/crtblas/blob/main/examples/scattering.py) is a complete program with the
interface of pytmatrix. It calculates how small particles such as ice crystals scatter light. See
[Light scattering by small particles](https://github.com/rudygt/crtblas/blob/main/docs/scattering.md).

## FP128 arrays

FP128 arrays use the dtype `crtblas.quad`, which is `QuadPrecDType()` from NumPy's
[`numpy-quaddtype`](https://pypi.org/project/numpy-quaddtype/) package. NumPy arithmetic and functions
such as `np.sqrt` and `np.exp` work on them, on the CPU.

- Write decimal constants as strings: `np.array(["0.1"], dtype=crtblas.quad)`. The Python literal
  `0.1` is already rounded to FP64.
- `x.astype(crtblas.quad)` converts integers and FP64 values exactly. It cannot bring back digits that
  were already lost, so compute the matrix entries in FP128 from the start.

### FP128 arithmetic on Windows

`matmul`, `eigh`, `solve` and `solve_spd` run at full speed on Windows. But your own arithmetic with FP128 arrays, such as
`a + b`, `a / b` or `np.sqrt(a)`, is about 70 times slower there than it could be. This part does not run in
crtblas, but in [numpy-quaddtype](https://github.com/numpy/numpy-quaddtype), the package that adds FP128 to
NumPy. Time for one number on a Ryzen 7 7800X3D, with numpy-quaddtype 1.1.0:

| | Add | Divide | Square root |
| --- | ---: | ---: | ---: |
| Package from PyPI | 1393 ns | 2771 ns | 3453 ns |
| The same source, with SLEEF built by Clang | 22 ns | 48 ns | 51 ns |

- **Cause:** Microsoft's compiler produces very slow code for SLEEF, the math library inside that package. The
  results are correct, and the Linux package is not affected.
- **What you can do:** leave as much as possible to `matmul` and `solve`, prepare data in FP64 where that is exact
  enough, or use Linux for programs with a lot of FP128 arithmetic.

## `Device`

```python
with crtblas.Device("4070") as gpu:
    ...
```

`Device(spec=None, accuracy="fast", *, verify=None)` opens one GPU. `spec` is a device index or part of its name; by
default the `CRTBLAS_DEVICE` environment variable or the best available GPU is used.
`crtblas.list_devices()` shows what is available. `crtblas.matmul`, `crtblas.eigh` and `crtblas.solve` are
shortcuts that use one shared default device.

- **`matmul(a, b, *, out=None)`**: product of two 2-D arrays. When both inputs are `DeviceArray` instances on
  this device, the product runs entirely on the GPU without copying over PCIe (writing into `out` if
  given) and returns a `DeviceArray`. If that raises `CrtblasError`, the contents of `out` are undefined.
  Otherwise the result is a NumPy array (`FP128` if either input is `crtblas.quad`, `complex128` if either
  input is complex, otherwise `float64`).
- **`upload(a)` / `empty(shape, dtype=np.float64)`**: allocate a 2-D matrix in GPU memory as a
  `DeviceArray`. Use `.T` for a zero-copy transpose view, `.upload(a)` to overwrite in place
  (`FP128` data only into an `FP128` array, because `float64` would round it),
  `.to_numpy()` to copy back to the CPU, and `.close()` (or `with`) to free it early.
- **`eigh(a)`**: all eigenvalues (ascending) and eigenvectors of a real symmetric matrix, in FP128. Like
  `numpy.linalg.eigh`, it uses the lower triangle and returns eigenvectors in columns. Errors are about
  1e-34 times the largest eigenvalue, so eigenvalues much smaller than that have fewer correct digits.
- **`solve(a, b)`**: solution `x` of the linear system `a @ x = b` in FP128, for a square real matrix `a`. Like
  `numpy.linalg.solve`, it takes a vector `b` or a matrix with one right-hand side in each column. See
  [Linear systems](#linear-systems).
- **`close()`**: frees the GPU memory (including any open `DeviceArray` buffers belonging to this device).
  Leaving the `with` block does this.

`accuracy` applies to `matmul`. `"fast"` is accurate relative to the largest entries of each row of `a` and
column of `b`. `"accurate"` raises an error if those entries differ so much in size that a result could lose
many digits. `"strict"` raises one if any input digit would be lost.

`verify` lets the GPU check its products, to find errors of an unstable GPU or its memory. A wrong product raises
an error. `"fast"` takes 0 to 3% more GPU time and finds most errors. `"full"` misses practically none, but takes
about 8% more for `N = 4096`, and more for smaller matrices. By default, the `CRTBLAS_VERIFY` environment variable
decides, else it is `"off"`. `solve_spd` is not checked. See [Accuracy](accuracy.md#checking-the-gpu).

## Linear systems

`solve` also works for matrices that are too ill-conditioned for FP64:

```python
import math

import numpy as np

import crtblas

# A multiple of the Hilbert matrix. All entries are integers, so even FP64 stores them exactly.
i = np.arange(20)
a = math.lcm(*range(1, 40)) // (i[:, None] + i + 1)
b = a.sum(axis=1)  # so all entries of x are 1

print(abs(np.linalg.solve(a, b) - 1).max())        # more than 10: no digit is right
print(float(abs(crtblas.solve(a, b) - 1).max()))   # at most about 1e-34
```

- **Accuracy:** errors are about 1e-34 times the largest entry in the same column of `x`, so much smaller
  entries have fewer correct digits. If the columns of `a` differ a lot in size, compare the terms
  `a[:, j] * x[j]` instead of the entries.
- **Limit:** condition numbers up to about 1e30. Above that, `solve` raises `numpy.linalg.LinAlgError`, as it
  does for a singular matrix.
- **Your numbers count:** `x` solves the system with exactly the `a` and `b` that you pass. If they are only
  known to FP64 precision and the matrix is ill-conditioned, the solution of your real problem can be far away.
- **Speed:** on a GTX 1080, 1,000 unknowns take about 0.2 s. For fewer than about 150, a CPU library such as
  python-flint is faster. See the
  [benchmarks](https://github.com/rudygt/crtblas/blob/main/docs/benchmarks.md#6-fp128-linear-systems-python) and
  [how it works](https://github.com/rudygt/crtblas/blob/main/docs/algorithm.md#linear-systems).

## More digits than FP128

`solve_spd` solves systems with a symmetric positive definite matrix in up to 1,024 bits (308 digits). It needs
[mpmath](https://mpmath.org): install `crtblas[multiprecision]`.

```python
import math

import mpmath
import numpy as np

import crtblas

mpmath.mp.prec = 512  # for your own arithmetic: mpmath rounds to 53 bits by default

# A multiple of the Hilbert matrix with a condition number of about 1e149
i = np.arange(100).astype(object)
a = math.lcm(*range(1, 200)) // (i[:, None] + i + 1)
b = a.sum(axis=1)  # so all entries of x are 1

x = crtblas.solve_spd(a, b, bits=1024)
print(mpmath.nstr(max(abs(x - 1)), 3))  # below 1e-140
```

- **Input:** arrays of `mpmath.mpf` or Python integers, `mpmath.matrix`, and NumPy arrays in FP64 or FP128, which
  are taken as exact. Only the lower triangle of `a` is used. The result is an array of `mpmath.mpf`.
- **Accuracy:** unlike `solve`, it does not refine the solution. A condition number of 1e50 costs 50 digits, so choose
  `bits` large enough. If no digit would be left, or if `a` is not positive definite, `solve_spd` raises
  `numpy.linalg.LinAlgError`.
- **When it helps:** first try `solve`, which is usually enough up to condition numbers of about 1e30.
- **Speed:** on an RTX 4070 Ti SUPER, 2,048 unknowns take 0.3 s with 256 bits. See the
  [benchmarks](https://github.com/rudygt/crtblas/blob/main/docs/benchmarks.md#7-linear-systems-with-256-to-1024-bits-python).

[examples/helium.py](https://github.com/rudygt/crtblas/blob/main/examples/helium.py) calculates the energy of the helium
atom. With 1,000 functions, FP128 is not enough, and 256 bits give an error of 2.5e-16.

## Errors and limits

`CrtblasError` means the GPU could not do the computation: NaN or infinity in the input, a matrix too
large for the device, or inputs refused by the accuracy mode. There is no silent fallback to the CPU.

- Products of NumPy arrays that are too large for the GPU are computed in blocks, with the same result.
  Products of `DeviceArray`s, `eigh` and `solve` are not: GPU memory and the driver's buffer limits apply to them.
- The inner dimension of a product is limited to 131071 (65535 for complex products with `"strict"`).
- Calls from several threads are safe and run one after another.
- crtblas cannot be used in a process forked from one that already used it. Use the "spawn" start
  method of `multiprocessing`.

## Development

```sh
make check-python     # also part of `make check`
# or, against the installed package:
uv run --with pytest python -m pytest tests/test_python.py

make packages         # build the source, Linux and Windows packages in dist/ (needs Docker)
packaging/test.sh     # test the Linux package in a clean container
```

To publish a release, set `__version__` in `python/crtblas/__init__.py` and push a matching tag, such as
`v0.4.2`. GitHub Actions then builds, tests and publishes the packages. After that, follow
[packaging/julia_artifacts.jl](https://github.com/rudygt/crtblas/blob/main/packaging/julia_artifacts.jl)
to give the Julia package the new library.
