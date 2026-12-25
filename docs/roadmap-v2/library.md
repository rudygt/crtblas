# Improvements that need no new hardware

Names of functions refer to `src/crtblas.cpp` in version 0.3.0.

## Limit the time of one GPU job

`submit_and_wait` sends a complete product to the GPU as one job. `split_gemm` cuts products into blocks only if they need too much memory, not if they take too long. Operating systems stop jobs that take too long:

| System | Limit by default |
| --- | --- |
| Windows | [2 seconds](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys) |
| Linux with an AMD GPU, up to 6.18 | [10 seconds](https://docs.kernel.org/6.18/gpu/amdgpu/module-parameters.html) |
| Linux with an AMD GPU, from 6.19 on | [2 seconds](https://docs.kernel.org/6.19/gpu/amdgpu/module-parameters.html) |
| Linux with an Intel GPU | The driver checks every 2.5 seconds whether the GPU still reacts (read on Linux 6.8) |

Fast cards don't get there, because the memory limit splits such products first. Slow GPUs with enough memory do:

| GPU | FP128 product that takes 2 seconds |
| --- | --- |
| Graphics of a Ryzen 7000 | N = 2,900. Measured: 1.7 seconds in one job at N = 2,700 |
| Intel Iris Xe, once [FP128 works without FP64](gpus.md#fp128-without-fp64) | N = 3,700 to 4,900 (estimated) |
| Radeon RX 580, with [13-bit channels](gpus.md#13-bit-channels) | N = 5,600 (estimated) |

A second reason: the screen can freeze while a long job runs on the GPU that draws it.

**Solution:** send several short jobs, each well below one second. A job can compute some of the channels (`vkCmdDispatchBase`) or some rows of tiles. The library can measure the speed in the first job and choose the size of the next ones.

Not tested: whether the drivers really stop a product after these times. On a computer in use, this test can end the desktop session.

## Choose the tile size

`gemm_dp4a.comp` computes tiles of 64 × 64 elements. [`dp4a-tile-128.patch`](prototypes/patches/dp4a-tile-128.patch) changes that to 128 × 128. The bits stay the same. Change of the speed of complete FP64 products:

| N | Graphics of a Ryzen 7000 | GTX 1080 | RTX 4070 Ti SUPER, without its matrix units |
| --- | --- | --- | --- |
| 64 | −19% | −18% | −21% |
| 128 | +3% | −14% | −28% |
| 256 | +8% | −8% | −7% |
| 512 | +16% | −3% | +2% |
| 1024 | +26% | +2% | +4% |
| 2048 | +35% | | |

In FP128 at N = 2048, both NVIDIA cards gain 7 to 8%.

The patch also has a problem with very large K. The larger tile needs more padding, and at K = 70,000 one buffer grows from 73 to 145 MB. If a driver allows only 128 MB per buffer, the library then refuses products that work today. Two tests fail for this reason on Mesa's CPU driver, and one of them also on a GTX 1080 with `CRTBLAS_MAX_BUFFER_MB=128`.

So the patch should not go in as it is. Better: keep both kernels, use the large tile for large products only, and let the GPU decide where that begins. If the buffers get too large, go back to the small tile. The function on `feat/khr-coopmat` that times two kernels (`coopmat_is_faster`) could do this. AMD graphics gain most.

## Faster complex products

`crtblas_zgemm` computes a complex product from four real ones. Since the residues are exact, two better formulas can be used without losing accuracy:

- **3M:** three real products instead of four. In floating point, this formula loses digits. With residues it does not.
- **2M** ([arXiv 2609.05419](https://arxiv.org/abs/2609.05419)): two real products, for moduli that have a square root of −1. These are the moduli whose prime factors are all of the form 4n + 1.

Real INT8 products for one complex product, all channels together:

| Format | Four products (today) | 3M | Best mix of 2M and 3M |
| --- | --- | --- | --- |
| FP64 | 64 | 48 | 35 |
| FP128 | 136 | 102 | 83 |

So the matrix product step could get up to 1.8 times faster. A complex product in FP128 does not exist yet.

## Gaps in FP128

- **alpha and beta:** `crtblas_qgemm` handles values other than alpha = ±1 and beta = 0 on the CPU, with one thread. `crtblas_qgemm_dev` refuses them. Solvers need C − A × B all the time, so this should run on the GPU.
- **A × Aᵀ:** `crtblas_dsyrk` saves almost half of the work in FP64. FP128 has no such function.
- **Linear solver** (Cholesky or LU): both existing roadmaps have it. It needs the two points above. A [simpler way](#linear-systems-in-fp128) needs only the products of today, and has been part of the Python package since version 0.3.0.
- **Numbers of very different size:** `accurate` mode refuses a row or column whose numbers differ by more than 32 bits in size. In FP64, a second check then decides whether the result is good enough. FP128 has no such check, so it refuses the matrices of a [real program](users.md#light-scattering-by-small-particles), for which `fast` mode is exact enough.
- **Powers of two against such differences:** often, one matrix has its large numbers where the other one has its small ones. Then multiply each column of A by a power of two and divide the matching row of B by it. This is exact, so the product stays the same, but `fast` mode loses fewer digits. The [light scattering program](users.md#the-program-in-python) gets its full accuracy back in this way. The library could choose such factors on its own. This is only an idea.
- **[numpy-quaddtype](https://github.com/numpy/numpy-quaddtype)** is the FP128 type that the Python package uses. Its own fast matrix product is switched off on Windows. It could call `crtblas`, or the [CPU backend](cpu.md).

## Linear systems in FP128

A [test with a real program](users.md#light-scattering-by-small-particles) shows that fast products are not enough: linear systems took about 70% of its FP128 time.

They need no new GPU code. FP64 gives a rough solution, an FP128 product shows what is still missing, and this is solved in the same way and added, until nothing changes any more. The method is known as iterative refinement.

### In Python

`crtblas.solve(a, b)` works like `numpy.linalg.solve`, but in FP128. It has been part of the Python package since version 0.3.0 ([documentation](https://github.com/rudygt/crtblas/blob/main/docs/python.md#linear-systems)).

- **All digits are right.** An ordinary solver loses more digits the closer a matrix is to a singular one (the higher its condition number). This one doesn't, because it knows exactly what is still missing. Most digits cancel in `b - a @ x`, so FP128 would normally be too short for that. But the library adds up exactly and rounds only once, so it is enough to compute the difference as one product: `[a, b] @ [-x, 1]`.
- **FP64 may fail completely.** Above a condition number of about 10¹⁶, no digit of the FP64 inverse is right. But multiplying the matrix by it makes the condition number up to 10¹⁶ times smaller, and this can be repeated ([Rump 2009](https://doi.org/10.1007/BF03186534)). `solve` works up to a condition number of about 10³⁰ and reports an error above that.

[`solve_check.py`](prototypes/solve_check.py) compared 1,904 solutions with FLINT at 2500 bits. The largest error is 3.2 × 10⁻³⁴, and errors above 3 × 10⁻³⁴ only occur for a condition number of 10³². `solve` also refused all of 400 matrices that are exactly singular.

Time for one system with a condition number of 10²⁰, including transfers. FLINT and mpmath need 192 bits for the same accuracy:

| Unknowns | `crtblas.solve`, RTX 4070 Ti SUPER | `crtblas.solve`, GTX 1080 | FLINT, 16 threads | mpmath |
| --- | --- | --- | --- | --- |
| 100 | 0.009 s | 0.010 s | **0.008 s** | 1.1 s |
| 200 | **0.022 s** | 0.023 s | 0.041 s | 8.1 s |
| 500 | **0.097 s** | 0.10 s | 0.28 s | Not measured |
| 1000 | **0.19 s** | 0.22 s | 1.4 s | Not measured |
| 2000 | **0.49 s** | 0.69 s | 6.8 s | Not measured |
| 4000 | **2.7 s** | 4.4 s | Not measured | Not measured |

Most of this time is spent on the CPU. NumPy computes in FP128 on one core only, so `solve` does these steps in threads, which made it about twice as fast as the first version. With 4000 unknowns on the RTX 4070 Ti SUPER, the products take 0.2 seconds, and the FP64 inverses on the CPU 1.6. For even larger systems, the GPU could help with these inverses too, but this is only an idea.

It takes only real matrices, because there are no complex FP128 numbers for NumPy. A complex system can be written as a real one of twice the size. The [light scattering program](users.md#the-program-in-python) does this for the systems that FP64 can't solve.

### In Julia

[`refine.jl`](prototypes/light-scattering/refine.jl) is the first version, written for the light scattering test. It also takes complex matrices, but it loses as many digits as an ordinary solver, and it uses LU in FP128 on the CPU if FP64 gets no digit right. This did not happen in the test.

It solved all 439 systems, in 4 to 5 rounds on average, and the results are as exact as those of LU in FP128. With all 8 cores of the CPU at work on both sides and a GTX 1080 for the products, it was 2.8 times faster than LU for systems with up to 120 unknowns, and 4.4 times for up to 200.

## More digits than FP128

With moduli up to 256, the method ends at 49 channels, which is enough for 164-bit numbers. The [13-bit moduli](gpus.md#13-bit-channels) go much further (at K = 2048):

| Format | 8-bit moduli | 13-bit moduli |
| --- | --- | --- |
| FP128 | 34 channels | 20 channels |
| 256-bit numbers | Impossible | 38 channels |
| 512-bit numbers | Impossible | 81 channels |
| 1024-bit numbers | Impossible | 161 channels |

There are users for this. SDPB, a program for theoretical physics, multiplies large matrices with hundreds of bits and already uses the same idea on CPUs, with FP64 instead of integers ([arXiv 2411.15300](https://arxiv.org/abs/2411.15300)). Computer algebra needs exact products modulo a number ([arXiv 2601.07508](https://arxiv.org/abs/2601.07508)). For both, a function that returns exact integer products would be enough.

SDPB is getting a GPU version as well (pull requests [319](https://github.com/davidsd/sdpb/pull/319), [320](https://github.com/davidsd/sdpb/pull/320) and [322](https://github.com/davidsd/sdpb/pull/322), all open in December 2026):

- **Method:** residues modulo primes of 14 bits. Each residue is split into two halves, and three INT8 products replace one product of the larger numbers (Karatsuba's method). So the fast INT8 units also work beyond the limit of 49 channels.
- **Size:** numbers with 704 to 1216 bits.
- **Speed:** the authors measured 3.6 s per iteration on one NVIDIA H200, and 71.7 s with 620 CPU processes.
- **Limits:** it needs CUDA. The authors call the code experimental, because no human has reviewed it yet.

This shows that the need is real, and that NVIDIA's data center GPUs will probably be covered. A version for other GPUs would still be new.

[`bigint_bench.cpp`](prototypes/bigint_bench.cpp) is a first prototype. It multiplies matrices of whole numbers with up to 5760 bits, and all results that were checked are exact. The times below are for complete products. [FLINT](https://flintlib.org) 3.6 is a CPU library for big numbers and used all 8 cores of a Ryzen 7 7800X3D:

| N | Bits | GTX 1080 | Graphics of a Ryzen 7000 | FLINT |
| --- | --- | --- | --- | --- |
| 512 | 256 | 0.07 s | | 0.09 s |
| 512 | 1024 | 0.33 s | 0.35 s | 0.41 s |
| 1024 | 256 | 0.30 s | | 0.59 s |
| 1024 | 1024 | 1.3 s | 1.9 s | 2.6 s |
| 2048 | 1024 | 5.2 s | | 18.2 s |

In the last row, the GTX 1080 needs only 0.7 s for the matrix products. Most of the rest is the work of the CPU, which computes the remainders and puts the results together, and copies. This is what a real function still needs:

- **Remainders and results on the GPU.** Both are matrix products too, and SDPB computes them on the GPU.
- **Numbers with an exponent.** The prototype only knows whole numbers. Rows and columns can be scaled as in FP128.
- **A format to pass the numbers,** such as that of MPFR or Arb.
- **A first user.** [users.md](users.md) has two candidates: the program for light scattering, because FP128 is not enough for extreme shapes, and ClusteredLowRankSolver.jl.

## Tests

- The exact FP128 tests stop at K = 96. [`fp128_exact_check.py`](prototypes/fp128_exact_check.py) goes up to K = 2048 and finds no error. A test like that belongs in `make check`.
- `tests/accuracy_report.py` loads `build/libcrtblas.so` by name, and `tests/test_zgemm.cpp` includes `dlfcn.h`. Neither works on Windows.

## Faster start

Opening a GPU takes 42 to 49 ms on the Ryzen graphics, 58 to 76 ms on the GTX 1080 and 114 to 158 ms on the RTX 4070 Ti SUPER, because the driver compiles all shaders each time. More kernels will make this longer. A `VkPipelineCache` on disk, or compiling each shader only when it is needed, would help.

## Reports from users

Nobody can own all of this hardware, so let users send results:

- **A command** such as `python -m crtblas report` that prints the GPU, the driver, the requirements it meets or misses, the result of a short exact test and the speed of each kernel. An issue template can ask for this text.
- **A button in the web demo** that opens a new GitHub issue with the same data filled in. The demo needs neither FP64 nor 64-bit integers, so it also reaches GPUs that the library excludes. It was measured on an Apple M2, for example.
