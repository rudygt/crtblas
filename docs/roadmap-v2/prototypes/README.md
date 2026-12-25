# Prototypes for roadmap v2

Small programs and patches behind the numbers in [roadmap v2](../README.md). They are not part of the library, and nothing in the library uses them.

## Build

```bash
sh docs/roadmap-v2/prototypes/build.sh            # for this computer (Linux)
sh docs/roadmap-v2/prototypes/build.sh windows    # .exe files, with MinGW-w64 on Linux or WSL2
```

The result is in `build/roadmap-v2/`, including the compiled kernels in `build/roadmap-v2/kernels/`. All `.exe` files build, but nobody has started them on Windows yet.

## Programs

| File | What it does |
| --- | --- |
| `gpu_kernels.py` | Writes matrix product kernels for one channel: today's dot product, 13-bit integers (signed and unsigned) and FP32, each with tiles of 64, 96 and 128 |
| `gpu_bench.cpp` | Times these kernels on a GPU and checks the results exactly |
| `cpu_channel.cpp` | The same for the CPU, with AVX-512 VNNI, AVX2 or SSE2 |
| `cpu_qgemm.cpp` | Complete FP128 products on the CPU, with the same bits as `crtblas` |
| `fp128_exact_check.py` | Compares FP128 results of the library with exact integers, up to K = 2048 |
| `moduli.py` | Counts the channels for each kind of multiplier and format, and the products needed for complex numbers |

From the root of the repository:

```bash
cd build/roadmap-v2
./gpu_bench 1080 kernels 2048 2048                    # part of the GPU's name, kernels, N, K
./gpu_bench 1080 kernels 256 131072 "dp4a mads madu"  # the largest K. fp32 only works up to K = 8192
OMP_NUM_THREADS=8 ./cpu_channel_avx2                  # threads = number of cores
./cpu_qgemm libopenblas.so ../libcrtblas.so 1080      # any BLAS library. The last two compare the bits with a GPU
cd ../..
python3 docs/roadmap-v2/prototypes/fp128_exact_check.py build/libcrtblas.so 1080
```

`cpu_qgemm` works with the OpenBLAS file from the folder `numpy.libs` next to an installed NumPy. On Linux, add this folder to `LD_LIBRARY_PATH`, because the file can need others from there.

On Windows, use the `.exe` files and `build/crtblas_eigh.dll`.

## Patches

| Patch | What it does | Status |
| --- | --- | --- |
| `patches/fp128-without-fp64.patch` | [FP128 on GPUs without FP64](../gpus.md#fp128-without-fp64) | Tests pass on four GPUs with FP64 switched off. Not tested on a GPU that really has none |
| `patches/dp4a-tile-128.patch` | [128 × 128 tiles](../library.md#choose-the-tile-size) for the dot product | Experiment, not ready: faster for large products, slower for small ones, and two tests with very large K fail if a buffer can only have 128 MB |

They apply to `main` at `26f90d4`, alone or together:

```bash
git apply docs/roadmap-v2/prototypes/patches/fp128-without-fp64.patch
make -j all
CRTBLAS_TEST_NO_FP64=1 ./build/test_qgemm --verify-edge 1080
CRTBLAS_TEST_NO_FP64=1 python3 tests/verify_f128_all_gpus.py 1080
```

For `feat/khr-coopmat`, add `--3way` to `git apply`.

Tests with the patches:

- **On real GPUs:** edge cases, buffers, splitting, complex products and FP128, and the exact tests for FP64 and FP128. All pass, for the FP64 patch also on an Intel Iris Plus 655 with `CRTBLAS_ALLOW_SOFT_DP4A=1`.
- **`make check` on Mesa's CPU driver, with both patches:** everything passes except `check-edge` and `check-zgemm`. Both pass with the FP64 patch alone, so the cause is the tile patch.
- **Not run:** `check-eigen`, `check-python` and `check-julia`, because LAPACK, numpy-quaddtype and Julia were missing.

## Results

| File | Content |
| --- | --- |
| `results/gpu-channel.txt` | Speed of all GPU kernels, also at the largest K and for small N |
| `results/cpu.txt` | Speed of the CPU kernels and of complete products |
| `results/iris-plus-655.txt` | Everything that was measured on the second computer |
| `results/patches.txt` | Both patches compared with `main` |
| `results/fp128-exact-check.txt` | Exact check of FP128, with and without FP64 |
| `results/moduli.txt` | Output of `moduli.py` |

## Test system

- **CPU:** Ryzen 7 7800X3D with 8 cores, GCC 11.4, OpenBLAS 0.3.20
- **GPUs:** RTX 4070 Ti SUPER, GTX 1080 limited to 150 W, and the graphics unit of the CPU (2 compute units, called RAPHAEL in the results)
- **Drivers:** NVIDIA 580.196.07, Mesa RADV 23.2.1
- **System:** Ubuntu 22.04 with Linux 6.8

Second computer: Core i5-8279U (4 cores, 2018) with Intel Iris Plus Graphics 655, Ubuntu 24.04 with Linux 6.8 and Mesa 25.2.8.
