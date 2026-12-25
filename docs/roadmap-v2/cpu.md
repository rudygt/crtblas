# A CPU backend with the same bits

## Why

- **It runs everywhere.** FP128 programs built on `crtblas` would work on computers without a suitable GPU, and on the oldest x86-64 processors.
- **It is much faster than what programs use now.** GCC computes `__float128` in software, one operation at a time.
- **The results have the same bits as on a GPU.** A program can use the CPU for small products and the GPU for large ones without changing its results. It can also check a GPU against the CPU.
- **Tests get simpler.** Many FP128 tests could run without a GPU or a Vulkan driver.

For FP64 there is no gain in speed: the CPU's own FP64 is faster. A CPU version would only be useful to get the same bits.

## What is proven

[`cpu_qgemm.cpp`](prototypes/cpu_qgemm.cpp) computes complete FP128 products on the CPU. It uses twelve primes of 22 bits and calls the `dgemm` of any BLAS library for each of them. It scales, cuts off and rounds like `crtblas`.

- **Same bits:** 0 of 76,609 results differ from those of an RTX 4070 Ti SUPER, and none from those of a GTX 1080.
- **Speed on a Ryzen 7 7800X3D** (8 cores, OpenBLAS 0.3.20), complete products:

| N | Prototype | Plain `__float128` loop, 16 threads |
| --- | --- | --- |
| 512 | 7 GFLOPS | 0.7 GFLOPS |
| 1024 | 20 GFLOPS | |
| 2048 | 28 GFLOPS | |

At N = 2048, the matrix products take 78% of the time.

## What is possible

Integer kernels are faster than the detour through `dgemm`, because CPUs have good instructions for small integers too. [`cpu_channel.cpp`](prototypes/cpu_channel.cpp) times one channel with them. Ryzen 7 7800X3D, N = 2048, 8 threads, all results exact:

| Instructions | Processors | Residues | Channels for FP128 | FP128, matrix product step only |
| --- | --- | --- | --- | --- |
| AVX-512 VNNI | AMD from Ryzen 7000 on, Intel servers from 2019 on | 8 bits | 34 | 120 GFLOPS |
| AVX-512 VNNI | The same | 13 bits | 20 | 98 GFLOPS |
| AVX2 | Intel from 2013 on, AMD from 2015 on | 13 bits | 20 | 75 GFLOPS |
| SSE2 | Every x86-64 processor | 13 bits | 20 | 36 GFLOPS |

`dgemm` in the prototype reaches 37 GFLOPS in the same step (17.2 billion operations in 470 ms). Even plain SSE2 is as fast as that.

**Estimated:** with the split and the reconstruction of the prototype, a complete product would reach about 55 GFLOPS with AVX-512 and 45 with AVX2.

This also changes how the GPU numbers look. A GTX 1080 reaches about 275 GFLOPS in FP128 at N = 2048. That is hundreds of times faster than the plain loop, but only 5 to 10 times faster than a good CPU version. The comparison in `docs/benchmarks.md` should then show both.

## Plan

1. **Use the 13-bit moduli of [step 2](gpus.md#step-2-13-bit-channels).** One set then serves AVX-512, AVX2, SSE2 and the new GPU kernels. The 8-bit version is only 20% faster on AVX-512 and needs its own split and reconstruction. It can come later.
2. **Write the scalar version first,** without any special instructions: exponents of rows and columns, split, matrix product, reconstruction. Compare its bits with a GPU and with the exact tests. `cpu_qgemm.cpp` shows all these steps, but it does not handle subnormal numbers, infinities and NaN, and its primes are chosen for K ≤ 2048.
3. **Add the fast kernels** and choose one when the program runs (`__builtin_cpu_supports`).
4. **Offer it as a device,** for example `crtblas_create("cpu")`. Then Python, Julia and the eigensolver work with it without changes. `crtblas_ctx` holds Vulkan objects today, so the CPU version should be a separate file that the public functions call.
5. **Never choose it silently for FP64,** where a normal BLAS library is faster.

## Things to know

- **Large K:** the library allows K up to 131,071, but sums of 8-bit products fit into 32 bits only up to K = 65,793. With 13 bits, reduce the sums after 128 products, as the GPU kernels do.
- **Large N:** the fast kernels are fastest when the part of A in use fits into the L2 cache. The prototype does not cut A into blocks. This matters for N well above 2048.
- **GCC 11 is not good with the intrinsics here.** It moves sums to memory and back, which halves the speed. The prototype uses assembly for the inner loop. Newer compilers may not need that.
- **Windows:** GCC can place AVX variables at unaligned addresses ([bug 54412](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412)). Use `-Wa,-muse-unaligned-vector-move` and keep buffers on the heap.
- **ARM (not tested):** `smlal` should fit 13-bit residues, and `sdot` 8-bit ones. This would cover the Raspberry Pi 5, Apple computers and Snapdragon.
- **Intel AMX (not tested)** has a unit for INT8 matrices in server processors. On paper it is 16 times as fast per core and clock cycle as this Ryzen. See [other hardware](other-hardware.md).
