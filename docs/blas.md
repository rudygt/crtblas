# Accelerating existing programs

`crtblas` can take over the FP64 matrix products of programs such as NumPy, SciPy and PySCF without changing them: `DGEMM`, `ZGEMM` (complex), and `DSYRK`, which multiplies a matrix by its own transpose. With `crtblas-run`, it also takes over Cholesky factorizations (`DPOTRF`). Large products run on the GPU; small ones, and any that the accuracy mode refuses, run on the program's own CPU BLAS.

## What to expect

This helps programs that spend most of their time multiplying large, dense `FP64` matrices. On an RTX 4070 Ti SUPER, compared with a good multithreaded CPU library:

| Program | What gets faster | Speedup |
| --- | --- | --- |
| PySCF, large molecules | DF-MP2 energies, with `-a fast` | 1.5–2.5×, or up to 1.4× for the whole run |
| PySCF, crystals | RPA energies, from about 16 atoms | about 2× (estimate) |
| [GEMMA](https://github.com/genetics-statistics/GEMMA) 1.0, in development (genetics) | Whole analysis of 8,000 samples and 500,000 variants | about 2× (estimate) |
| NumPy | `X.T @ X` and `np.cov`, from about 2,000 columns | 2–3× (estimate) |
| NumPy, SciPy, scikit-learn | Cholesky factorizations (`np.linalg.cholesky`, `scipy.linalg.cho_factor`, Gaussian processes) | 2.5× for 8,000 rows, 4× for 16,000 (estimate) |

Little or nothing is gained by small products, sparse matrices and other solvers such as `np.linalg.solve`. See [how this was measured](benchmarks.md#4c-other-programs-estimates).

## `crtblas-run`

This works on Linux with programs that load their BLAS as a shared library:

```bash
pip install crtblas            # or, for programs outside this environment: uv tool install crtblas
crtblas-run -v python your_program.py
```

- The program does not need to be written in Python, or to use the same Python environment.
- `-v` prints every product computed on the GPU and a summary, `-d 4070` chooses the device, and `-a fast` the accuracy mode. The [environment variables](#environment-variables) below work as well.
- An optional `--` ends the launcher options, as in `crtblas-run -v -- python your_program.py`. Arguments after the program name go to the program unchanged.
- Programs that yours starts use the GPU too.
- Without a usable GPU, it says so and runs the program on the CPU. This includes WSL2 if it has no Vulkan driver for the GPU.
- **Tune CPU BLAS threads on mixed CPU/GPU workloads:** On SMT CPUs such as the Ryzen 7800X3D, default 16-thread OpenBLAS can stall CPU steps between GPU calls (e.g., PySCF crystal RPA's `ecorr_w`), leaving the GPU below 10% duty cycle so it downclocks (`P0 → P3`). Setting `OPENBLAS_NUM_THREADS=7 OMP_NUM_THREADS=7` cut a 16-Si `KRPA` run on an RTX 4070 Ti SUPER from `6.89 s` to `3.50 s`.

## `LD_PRELOAD` shim

`crtblas-run` preloads this library. After [building the project](development.md), you can also do that yourself:

```bash
LD_PRELOAD=$PWD/build/libcrtblas_shim.so \
  CRTBLAS_DEVICE=4070 \
  CRTBLAS_VERBOSE=1 \
  python3 tests/test_numpy_shim.py
```

Tested with NumPy 1.19 to 2.5 and SciPy 1.5 to 1.18. NumPy computes `A @ A.T`, `A.T @ A` and `np.cov` with `DSYRK`. For those, crtblas uploads `A` once and computes one triangle on the GPU. The names without a `64_` suffix are assumed to take 32-bit integers, so a BLAS that uses them with 64-bit integers (such as MKL's ILP64 interface) is not supported.

**Cholesky factorizations** (`DPOTRF`) of at least 2,048 rows also run on the GPU, except in `strict` mode. The error is about as large as that of LAPACK, also for nearly singular matrices, so `fast` and `accurate` give the same result. If a pivot is nonpositive or so close to zero that rounding could change its sign, the program's own LAPACK retries the original matrix on the CPU and determines whether the factorization succeeds. The matrix must fit into one GPU buffer, which allows about 23,000 rows on NVIDIA GPUs. Larger ones run on the CPU.

The shim intercepts `dgemm_`, `dsyrk_`, `zgemm_`, and their `cblas_` versions (32-bit integers), the `64_` ILP64 variants, and the `scipy_`-prefixed versions of all of these, which newer NumPy and SciPy wheels use. For Cholesky factorizations, these are `dpotrf_`, `dpotrf_64_`, `scipy_dpotrf_` and `scipy_dpotrf_64_`. It is safe to use in programs that call `fork()`.

## FlexiBLAS hook plugin

[Build the project](development.md) and install `build/libflexiblas_hook_crtblas.so` and `build/libcrtblas.so` into your FlexiBLAS hook directory (e.g. `/usr/lib64/flexiblas/` or `$(flexiblas-config --libdir)/flexiblas/`), then enable with an environment variable or `~/.flexiblasrc`:

```bash
FLEXIBLAS_HOOK=CRTBLAS CRTBLAS_DEVICE=4070 CRTBLAS_VERBOSE=1 ./your_flexiblas_app
```

Or configure persistently in `~/.flexiblasrc`:

```ini
hooks_enabled = CRTBLAS

[HOOK-CRTBLAS]
device = 4070
accuracy = accurate
min_ops = 134217728
min_ai = 32
verbose = 1
```

*(For ILP64 `libflexiblas64`, use `libflexiblas_hook_crtblas64.so`, `FLEXIBLAS64_HOOK=CRTBLAS64`, and `~/.flexiblas64rc` with a `[HOOK-CRTBLAS64]` section.)*

To run from the build tree without installing, set `FLEXIBLAS_LIBRARY_PATH=$PWD/build` (`FLEXIBLAS64_LIBRARY_PATH` for ILP64).

The plugins use the FlexiBLAS 3.x hook interface and pass declined calls on to the next hook or backend. They are tested against FlexiBLAS 3.6.0 with Fortran `dgemm_`, CBLAS `cblas_dgemm` and hook chaining, and against FlexiBLAS 3.4.4 also with the Fortran and CBLAS versions of `DSYRK` and `ZGEMM`, and need no FlexiBLAS headers to build.

## Environment variables

These apply to both the shim and the hook plugin. `CRTBLAS_DEVICE`, `CRTBLAS_NO_COOPMAT`, `CRTBLAS_COOPMAT`, `CRTBLAS_NO_DIRECT_UPLOAD`, `CRTBLAS_DEBUG` and `CRTBLAS_ALLOW_SOFT_DP4A` also apply to programs that use the C or Python API.

- `CRTBLAS_DEVICE` — Device index (`0`, `1`, `2`) or case-insensitive substring (`4070`, `1080`, `radv`). Auto-selects the first discrete DP4A GPU if unset.
- `CRTBLAS_MIN_OPS` — Minimum number of real multiply-adds to offload to GPU: $M \cdot N \cdot K$ for `DGEMM`, $\frac{1}{2} N^2 K$ for `DSYRK`, $4 \cdot M \cdot N \cdot K$ for `ZGEMM` (default: `134217728`, which is $N = 512$ for square `DGEMM` and $N \approx 323$ for square `ZGEMM`). Smaller calls pass through to CPU BLAS.
- `CRTBLAS_MIN_AI` — Minimum arithmetic intensity in FLOPs/byte, $\frac{2MNK}{8(MK + KN + MN)}$ for `DGEMM`, $\frac{N^2 K}{8(NK + N^2)}$ for `DSYRK` and $\frac{8MNK}{16(MK + KN + MN)}$ for `ZGEMM`, to offload over PCIe (default: `32`). Keeps skinny PCIe-bound contractions on CPU cache.
- `CRTBLAS_MIN_CHOLESKY` — Shim only: minimum number of rows of a Cholesky factorization to run on the GPU (default: `2048`).
- `CRTBLAS_ACCURACY` — `strict` (zero input-bit truncation; exact $\le 0.5$ ULP product or CPU fallback), `accurate` *(default; runs on the CPU if a result could lose too many digits, see [Accuracy](accuracy.md))*, or `fast` (NaN/Inf guard only; standard Ozaki-II normwise accuracy).
- `CRTBLAS_MAX_SPREAD` — Optional explicit override for max allowed intra-row/col exponent spread (`0` disables the spread check while preserving NaN/Inf and `strict` truncation checks).
- `CRTBLAS_NO_COOPMAT=1` — Force the universal DP4A shader even on GPUs with matrix units.
- `CRTBLAS_COOPMAT` — Testing only: `khr` uses `VK_KHR_cooperative_matrix` even if DP4A is faster, `nv` uses `VK_NV_cooperative_matrix`.
- `CRTBLAS_NO_DIRECT_UPLOAD=1` — Testing only: copy matrices through a transfer area even if the CPU can write directly into GPU memory (Resizable BAR).
- `CRTBLAS_DEBUG=1` — Print how fast the matrix units are when a device is opened, and whether they are used. Please include this in reports about AMD and Intel GPUs.
- `CRTBLAS_ALLOW_SOFT_DP4A=1` — Testing only: accept devices without hardware-accelerated DP4A, such as `llvmpipe`.
- `CRTBLAS_VERBOSE` — `0` hides the message about repeatedly refused products. `1` logs per-call timings and exit summary to `stderr`, or a notice if the program loaded a BLAS library but no `DGEMM`, `DSYRK`, `ZGEMM` or `DPOTRF` call was intercepted.
- `CRTBLAS_DISABLE=1` — Bypass GPU offload completely. `crtblas-run` skips the GPU check and leaves `LD_PRELOAD` unchanged.
