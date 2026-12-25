# Prototypes for roadmap v2

Small programs and patches behind the numbers in [roadmap v2](../README.md). They are not part of the library, and nothing in the library uses them.

## Build

```bash
sh docs/roadmap-v2/prototypes/build.sh            # for this computer (Linux)
sh docs/roadmap-v2/prototypes/build.sh windows    # .exe files, with MinGW-w64 on Linux or WSL2
```

The result is in `build/roadmap-v2/`, including the compiled kernels in `build/roadmap-v2/kernels/`. All `.exe` files build, but nobody has started them on Windows yet.

On a Mac with an Apple chip, `build.sh` needs only Apple's command line tools. It builds `cpu_channel_arm`, `cpu_qgemm` and `metal_bench` there.

## Programs

| File | What it does |
| --- | --- |
| `gpu_kernels.py` | Writes matrix product kernels for one channel: today's dot product, 13-bit integers (signed and unsigned) and FP32, each with tiles of 64, 96 and 128 |
| `gpu_bench.cpp` | Times these kernels on a GPU and checks the results exactly |
| `metal_bench.swift` | Kernels written for Apple GPUs in Metal, compared with Apple's own FP32 product |
| `cpu_channel.cpp` | The same for the CPU, with AVX-512 VNNI, AVX2 or SSE2 |
| `cpu_channel_arm.cpp` | The same for ARM64, with `smmla`, `sdot` or `smlal` |
| `cpu_qgemm.cpp` | Complete FP128 products on the CPU, with the same bits as `crtblas` |
| `fp128_exact_check.py` | Compares FP128 results of the library with exact integers, up to K = 2048 |
| `soft_quad.hpp` | FP128 numbers for compilers without `__float128`. `soft_quad_check.cpp` compares them with GCC |
| `bigint_bench.cpp` | [Exact products of big integers](../library.md#more-digits-than-fp128) with up to 5760 bits on a GPU. `bigint_check.py` checks every result and times FLINT, a CPU library |
| `solve_check.py` | Compares [`crtblas.solve`](../library.md#in-python) with FLINT at 2500 bits |
| `light-scattering/` | Tests with [real programs](../users.md#light-scattering-by-small-particles), see [below](#light-scattering) |
| `moduli.py` | Counts the channels for each kind of multiplier and format, and the products needed for complex numbers |

From the root of the repository:

```bash
cd build/roadmap-v2
./gpu_bench 1080 kernels 2048 2048                    # part of the GPU's name, kernels, N, K
./gpu_bench 1080 kernels 256 131072 "dp4a mads madu"  # the largest K. fp32 only works up to K = 8192
OMP_NUM_THREADS=8 ./cpu_channel_avx2                  # threads = number of cores
./cpu_qgemm libopenblas.so ../libcrtblas.so 1080      # any BLAS library. The last two compare the bits with a GPU
OMP_NUM_THREADS=8 ./bigint_bench 1080 kernels 2048 1024    # N, bits. With more threads than cores it is much slower
cd ../..
python3 docs/roadmap-v2/prototypes/fp128_exact_check.py build/libcrtblas.so 1080
python3 docs/roadmap-v2/prototypes/bigint_check.py flint 2048 1024 16      # N, bits, threads. Needs python-flint
python3 docs/roadmap-v2/prototypes/solve_check.py 1080 conditioned         # or named, scaled, singular. Needs python-flint
```

`solve_check.py` needs version 0.3.0 or later of the Python package. This branch still has an older one, so install it with `pip install crtblas`.

`cpu_qgemm` works with the OpenBLAS file from the folder `numpy.libs` next to an installed NumPy. On Linux, add this folder to `LD_LIBRARY_PATH`, because the file can need others from there.

On Windows, use the `.exe` files and `build/crtblas_eigh.dll`.

On a Mac:

```bash
cd build/roadmap-v2
./metal_bench 2048        # N
./cpu_channel_arm 4 8     # numbers of threads
./cpu_qgemm /System/Library/Frameworks/Accelerate.framework/Accelerate
```

## Light scattering

`light-scattering/` tests `crtblas` in [TransitionMatrices.jl](https://github.com/JuliaRemoteSensing/TransitionMatrices.jl) (MIT license):

| File | What it does |
| --- | --- |
| `transition-matrices.patch` | Lets the package call other functions for matrix products and linear systems in FP128 |
| `refine.jl` | [Solves linear systems in FP128](../library.md#linear-systems-in-fp128) with nothing but products |
| `particle.jl` | Calculates one particle with 320 bits, in FP64, in FP128 and with `crtblas` |
| `solver_bench.jl` | Compares `refine.jl` with LU in FP128 on the CPU |
| `other_methods.jl` | Compares the methods of the package that need more digits with those that don't |
| `spheroid.jl` | Calculates the [flat particles](../users.md#how-far-fp64-and-fp128-reach) that don't work in pytmatrix |
| `stable.jl` | Calculates spheroids in FP64 with the better method of the package, `stable = true` |
| `many_particles.jl` | Calculates such particles in several processes at the same time |
| `rustmatrix_test.py` | The same particles in rustmatrix, a port of pytmatrix to Rust |
| `make_nasa.py` | Builds [NASA's Fortran programs](../users.md#how-fast-it-is) in FP64 and FP128 as command line tools |

From the root of the repository, with Julia 1.10 or later:

```bash
git clone https://github.com/JuliaRemoteSensing/TransitionMatrices.jl build/TransitionMatrices.jl
git -C build/TransitionMatrices.jl checkout 40925a5d302e404a442707b842323d79df4cb17d
git -C build/TransitionMatrices.jl apply $PWD/docs/roadmap-v2/prototypes/light-scattering/transition-matrices.patch
julia --project=build/light -e 'using Pkg; Pkg.develop([PackageSpec(path = "build/TransitionMatrices.jl"), PackageSpec(path = "julia")]); Pkg.add("Quadmath")'

export CRTBLAS_LIBRARY=$PWD/build/libcrtblas.so
cd docs/roadmap-v2/prototypes/light-scattering
julia -t 16 --project=../../../../build/light particle.jl 1080 20 40 60 400       # GPU, radius, height, order, points
julia -t 16 --project=../../../../build/light solver_bench.jl 1080 100 640        # GPU, order, points
julia -t 16 --project=../../../../build/light other_methods.jl 10 60 400 320 50,60,72 60
julia -t 16 --project=../../../../build/light spheroid.jl 1080 64,128 20:44:200    # GPU, number types, size:order:points
julia -t 4 --project=../../../../build/light stable.jl 30:3:68:272                 # size:axis ratio:order:points
julia --project=../../../../build/light many_particles.jl 1080 8 2 2 30:61:246     # GPU or cpu, processes, then threads and particles for each
python3 rustmatrix_test.py                                                         # after pip install rustmatrix
```

NASA's programs are not in this repository. `make_nasa.py` needs gfortran and six files from [NASA's page](https://www.giss.nasa.gov/staff/mmishchenko/tmatrix/), which are listed in the script:

```bash
python3 make_nasa.py ../../../../build/nasa-files ../../../../build/nasa gfortran    # downloaded files, output folder, compiler
ulimit -s unlimited
../../../../build/nasa/amplq 30 3 1.311 0.001 2       # FP128: size, axis ratio, refractive index, accuracy, NDGS
```

## Patches

| Patch | What it does | Status |
| --- | --- | --- |
| `patches/fp128-without-fp64.patch` | [FP128 on GPUs without FP64](../gpus.md#fp128-without-fp64) | Tests pass on an Apple M2, whose GPU has no FP64, and on four GPUs with FP64 switched off |
| `patches/no-float128.patch` | Builds the library with compilers that have no `__float128` | Tested on a Mac. For ARM64 Linux it uses `long double`, which is not tested |
| `patches/dp4a-tile-128.patch` | [128 × 128 tiles](../library.md#choose-the-tile-size) for the dot product | Experiment, not ready: faster for large products, slower for small ones, and two tests with very large K fail if a buffer can only have 128 MB |

These patches are for the library. They apply to version 0.3.0 and to `main` at `26f90d4`, alone or together, in any order:

```bash
git apply docs/roadmap-v2/prototypes/patches/fp128-without-fp64.patch
make -j all
CRTBLAS_TEST_NO_FP64=1 ./build/test_qgemm --verify-edge 1080
CRTBLAS_TEST_NO_FP64=1 python3 tests/verify_f128_all_gpus.py 1080
```

For `feat/khr-coopmat`, add `--3way` to `git apply`.

Tests with the patches:

- **On real GPUs:** edge cases, buffers, splitting, complex products and FP128, and the exact tests for FP64 and FP128. All pass, for the FP64 patch also on an Intel Iris Plus 655 with `CRTBLAS_ALLOW_SOFT_DP4A=1`.
- **On an Apple M2, with the first two patches:** the exact FP128 tests, and the edge cases with the same bits as on a GTX 1080. `test_qgemm.cpp` itself needs `__float128`, so its calls were recorded on the GTX 1080 and repeated on the Mac.
- **`make check` on Mesa's CPU driver, with the FP64 patch and the tile patch:** everything passes except `check-edge` and `check-zgemm`. Both pass with the FP64 patch alone, so the cause is the tile patch.
- **Not run:** `check-eigen`, `check-python` and `check-julia`, because LAPACK, numpy-quaddtype and Julia were missing.

## The library on a Mac

It needs [MoltenVK](https://github.com/KhronosGroup/MoltenVK/releases), which translates Vulkan to Metal. These steps were tested with version 1.4.2.

```bash
git apply docs/roadmap-v2/prototypes/patches/fp128-without-fp64.patch docs/roadmap-v2/prototypes/patches/no-float128.patch
make build/spv_embed.hpp      # needs glslangValidator. The file can also come from another computer

# with MoltenVK-macos.tar unpacked next to the repository
M=$(cd ../MoltenVK/MoltenVK && pwd)
clang++ -O3 -std=c++17 -Iinclude -Ibuild -I$M/include -dynamiclib src/crtblas.cpp $M/dynamic/dylib/macOS/libMoltenVK.dylib \
  -Wl,-rpath,$M/dynamic/dylib/macOS -o build/libcrtblas.dylib

export CRTBLAS_ALLOW_SOFT_DP4A=1      # the driver emulates the dot product
python3 docs/roadmap-v2/prototypes/fp128_exact_check.py build/libcrtblas.dylib M2      # needs NumPy
```

`build/roadmap-v2/cpu_qgemm` can compare its bits with this library as well.

## Results

| File | Content |
| --- | --- |
| `results/gpu-channel.txt` | Speed of all GPU kernels, also at the largest K and for small N |
| `results/cpu.txt` | Speed of the CPU kernels and of complete products |
| `results/iris-plus-655.txt` | Everything that was measured on the second computer |
| `results/apple-m2.txt` | Everything that was measured on the Mac |
| `results/patches.txt` | Both patches compared with `main` |
| `results/fp128-exact-check.txt` | Exact check of FP128, with and without FP64 |
| `results/moduli.txt` | Output of `moduli.py` |
| `results/bigint.txt` | Products of big integers on two GPUs and with FLINT |
| `results/light-scattering.txt` | Everything that was measured with TransitionMatrices.jl, rustmatrix, NASA's programs and the new program in Python |
| `results/solve.txt` | Accuracy and speed of `crtblas.solve` |

## Test system

- **CPU:** Ryzen 7 7800X3D with 8 cores, GCC and gfortran 11.4, OpenBLAS 0.3.20, FLINT 3.6.0 (python-flint 0.9.0), Julia 1.13.5
- **GPUs:** RTX 4070 Ti SUPER, GTX 1080 limited to 150 W, and the graphics unit of the CPU (2 compute units, called RAPHAEL in the results)
- **Drivers:** NVIDIA 580.196.07, Mesa RADV 23.2.1
- **System:** Ubuntu 22.04 with Linux 6.8

Second computer: Core i5-8279U (4 cores, 2018) with Intel Iris Plus Graphics 655, Ubuntu 24.04 with Linux 6.8 and Mesa 25.2.8.

Mac: Apple M2 with 4 fast and 4 small CPU cores and 10 GPU cores, macOS 27.3, Apple clang 21, MoltenVK 1.4.2.
