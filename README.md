# crtblas

**Fast quad-precision (`FP128`) and double-precision (`FP64`) matrix products on consumer GPUs, from any vendor.**

Gaming GPUs are slow at `FP64` and have no `FP128` hardware at all, but they are very fast at multiplying small integers. `crtblas` turns one into the other: it splits each matrix into many small-integer matrices, multiplies those exactly, and combines the results with a single rounding at the end ([how it works](docs/algorithm.md)).

- **`FP128` with about 34 digits:** matrix products, all eigenvalues and eigenvectors of symmetric matrices, and linear systems (only in Python).
- **`FP64` faster than the GPU's own `FP64`:** up to 13× on an RTX 4070 Ti SUPER.
- **Any vendor:** plain Vulkan 1.3, tested on NVIDIA and AMD. It uses the matrix units of the GPU where they are faster: NVIDIA's Tensor Cores, and those of newer AMD GPUs.
- **Reproducible:** the results are bit-identical on every GPU tested.
- **Use it from Python, Julia or C/C++**, or let it speed up NumPy, SciPy and PySCF without changing them.

## Try it in your browser

[![A photo, the same photo in dense fog, noise after undoing the fog in FP64, and the photo recovered in FP128](web/preview.jpg)](https://rudygt.github.io/crtblas/)

[This demo](https://rudygt.github.io/crtblas/) hides a photo in fog and brings it back, on your own GPU. `FP64` has too few digits for that, and `FP128` has enough. It uses the same method, [rewritten for WebGPU](web/README.md).

In the [second demo](https://rudygt.github.io/crtblas/scattering/), sunlight hits a flat ice crystal. With `FP64`, more light can come out than went in. With `FP128`, the numbers add up.

## Quick start (Python)

```bash
uv add crtblas     # or: pip install crtblas
```

Prebuilt for Linux and Windows on x86-64, Python 3.12 or later. You need only a GPU driver with Vulkan 1.3 and, on Linux, the Vulkan loader (`libvulkan1` on Debian and Ubuntu). On Windows, products, eigenvalues and linear systems are fast, but [NumPy's own `FP128` arithmetic is very slow](docs/python.md#fp128-arithmetic-on-windows).

```python
import numpy as np
import crtblas

# The 16 x 16 Hilbert matrix, computed in FP128 from the start.
i = np.arange(16).astype(crtblas.quad)
a = 1 / (i[:, None] + i + 1)

with crtblas.Device() as gpu:
    c = gpu.matmul(a, a)            # matrix product
    w, v = gpu.eigh(a)              # all eigenvalues and eigenvectors
    x = gpu.solve(a, np.ones(16))   # linear system a @ x = 1

print(float(w[0]))                                   # 9.1974198206514...e-23, correct
print(np.linalg.eigvalsh(a.astype(np.float64))[0])   # about -8.7e-18: even the sign is wrong
```

If `FP128` is not enough, `solve_spd` solves positive definite systems [in up to 1,024 bits](docs/python.md#more-digits-than-fp128). See the [Python guide](docs/python.md) for `FP128` arrays, accuracy modes and limits.

## Speed up existing programs

On Linux, `crtblas-run` (part of the Python package) starts a program with its large `FP64` matrix products on the GPU. You don't need to change the program, and it doesn't have to be written in Python:

```bash
crtblas-run -v python your_program.py     # -v shows what runs on the GPU
```

It helps programs that spend most of their time multiplying large, dense `FP64` matrices, such as quantum chemistry, genetics, and statistics on tables with thousands of columns. On an RTX 4070 Ti SUPER, compared with a good multithreaded CPU library:

| Program | What gets faster | Speedup |
| --- | --- | --- |
| PySCF, large molecules | DF-MP2 energies, with `-a fast` | 1.5–2.5×, or up to 1.4× for the whole run |
| PySCF, crystals | RPA energies, from about 16 atoms | about 2× (estimate) |
| [GEMMA](https://github.com/genetics-statistics/GEMMA) 1.0, in development (genetics) | Whole analysis of 8,000 samples and 500,000 variants | about 2× (estimate) |
| NumPy | `X.T @ X` and `np.cov`, from about 2,000 columns | 2–3× (estimate) |
| NumPy, SciPy, scikit-learn | Cholesky factorizations (`np.linalg.cholesky`, `scipy.linalg.cho_factor`, Gaussian processes) | 2.5× for 8,000 rows, 4× for 16,000 (estimate) |

Small products, sparse matrices and other solvers such as `np.linalg.solve` gain little or nothing. See [how this was measured](docs/benchmarks.md#4c-other-programs-estimates) and [all settings](docs/blas.md), which also describes a plugin for FlexiBLAS.

## Julia

```julia
using Pkg
Pkg.add(url = "https://github.com/rudygt/crtblas", subdir = "julia")
Pkg.add("Quadmath")     # the Float128 type

using CrtBLAS, Quadmath
A = Float128[1 // (i + j - 1) for i in 1:16, j in 1:16]
Device() do gpu
    C = matmul(gpu, A, A)
    values, vectors = eigh(gpu, A)
end
```

It has the same prebuilt library and needs Julia 1.10 or later. See the [Julia guide](julia/README.md).

## Results

RTX 4070 Ti SUPER, GPU time without transfers:

| Workload | `crtblas` | Compared with |
| --- | ---: | --- |
| `FP128` product, `N = 4096` | **4.36 TFLOPS** | 6.4× the card's own `FP64` speed |
| `FP64` product, `N = 4096` | **9.26 TFLOPS** | 13.5× the card's own `FP64` speed |
| `FP64` products from quantum chemistry (PySCF) | **4.3–5.5 TFLOPS** | 7.9–9.6× cuBLAS 13, and 1.02–1.28× its `FP64` emulation |

- **Transfers matter:** copying the matrices to the GPU and back is included in the full time, which for the `FP128` product above is 70 ms instead of 32 ms.
- **Where cuBLAS is faster:** on large square random matrices, its `FP64` emulation beats `crtblas` by 15–25%.
- **Without Tensor Cores (GTX 1080):** up to **617 GFLOPS** in `FP64` (2.5–2.8× native, 2.0–2.5× cuBLAS 12 on PySCF) and **280 GFLOPS** in `FP128` — faster in quad precision than the card's own native `FP64`.
- **Eigenvalues:** all eigenvalues and eigenvectors of a 2048 × 2048 `FP128` matrix take 0.93 s in total, with errors of about `2e-34`.
- **Linear systems:** on a GTX 1080, a system with 2,000 unknowns takes 0.7 s in total, 10× faster than the multiprecision library FLINT on 16 CPU threads. The error is about `1e-34`, even if the matrix is far too ill-conditioned for `FP64`.

**What the extra digits are for:** the two lowest energy levels of a particle in a double well can be so close that `FP64` cannot tell them apart ([examples/tunnel.py](examples/tunnel.py)):

| Source | Energy gap |
| --- | --- |
| `FP64` | `3.49e-14` (rounding noise) |
| **`FP128` with `crtblas`** | **`1.508533464e-23`** |
| Theory | `1.508533465e-23` |

**A complete program:** [examples/scattering.py](examples/scattering.py) calculates how small particles such as ice crystals scatter light. It has the interface of pytmatrix, but flat and long particles can be more than twice as large, because the critical part is computed in `FP128`. See [Light scattering by small particles](docs/scattering.md).

[All benchmarks](docs/benchmarks.md) cover more sizes, the GTX 1080, an AMD integrated GPU, complete PySCF runs and how everything was measured.

## C and C++

`crtblas_f128_t` has the same memory layout as `__float128` in GCC and Clang and `REAL(16)` in Fortran:

```c
#include "crtblas.h"

crtblas_ctx_t *ctx = crtblas_create(NULL); /* or "4070", "1080", "radv" */
crtblas_f128_t one  = {0, 0x3FFF000000000000ULL};
crtblas_f128_t zero = {0, 0};
crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
              M, N, K, one, A, K, B, N, zero, C, N, NULL);
crtblas_destroy(ctx);
```

`crtblas_dgemm` does the same for `double`. The whole API is in [include/crtblas.h](include/crtblas.h), and [examples/fp128_eigen.hpp](examples/fp128_eigen.hpp) is the eigensolver.

## Accuracy

The integer arithmetic is exact, so apart from the final rounding the only error comes from scaling the inputs. You choose what happens when a row or column mixes very large and very small numbers:

| Mode | Behavior |
| --- | --- |
| `fast` | Accurate relative to the largest entries of each row and column |
| `accurate` | Refuses products in which a result could lose many digits |
| `strict` | Returns only correctly rounded results, and refuses everything else |

A refused product returns an error in Python and C, and runs on the CPU in existing programs. See [Accuracy](docs/accuracy.md) for the exact guarantees and tests.

## Build from source

```bash
sudo apt install build-essential glslang-tools libvulkan-dev mesa-vulkan-drivers python3-numpy
make -j
make check     # runs without a GPU, on Mesa's CPU Vulkan driver
```

The GPU must support `shaderFloat64`, `shaderInt64` and hardware integer dot products. See [Development](docs/development.md) for the build outputs, tests on real GPUs and benchmark commands.

## Documentation

- [Python guide](docs/python.md)
- [Julia guide](julia/README.md)
- [Accelerating existing programs](docs/blas.md)
- [Light scattering by small particles](docs/scattering.md)
- [Ideas for applications, and what the first tests showed](docs/applications.md)
- [Benchmarks](docs/benchmarks.md)
- [Accuracy and numerical contract](docs/accuracy.md)
- [How it works, and references](docs/algorithm.md)
- [Development](docs/development.md)
- [Ideas that are not built yet](docs/ideas.md)

## License

Apache-2.0, see [LICENSE](LICENSE).
