# Roadmap

Ideas for `crtblas`, most useful first. Nothing here is promised.

## Next

- **Matrix units on AMD and Intel.** The code for `VK_KHR_cooperative_matrix` is there and tested on an RTX 4070 Ti SUPER. It still needs a test and timings on AMD RDNA3 or RDNA4 and on Intel Arc. If you have one, please run `build/test_coopmat` and `build/test_crtblas --bench` with `CRTBLAS_DEBUG=1`, and open an issue with the output.
- **Faster copies to and from the GPU.** In large products called from the CPU, copying takes longer than computing.
- **Measured speedups for existing programs.** GEMMA and PySCF on crystals are estimates so far.

## Later

- **Many small products in one batch,** without waiting for the GPU after each one.
- **`DTRSM` and `DSYMM`** for programs that use `crtblas-run`, and linear solvers such as `np.linalg.solve`.
- **`FP128` linear solver** (Cholesky or LU). First, a cheap test must show that it clearly beats all CPU cores on real matrices.
- **`crtblas-run` on Windows.**
- **PySCF plugin** that keeps its integrals on the GPU.
- **Example with Gaussian processes** or another method built on large kernel matrices.
- **More than one pass for values of very different sizes,** instead of refusing such products in `accurate` mode.

## Maybe, in a separate repository

- **Mac version, `FP128` only.** On an M2, the GPU could at best reach 150–200 GFLOPS in `FP64`, and Apple's own CPU library reaches 250–300. In `FP128`, the GPU's best case is 75–100 GFLOPS.

## Done

- GPU-resident buffers, complex `FP64` products, `DSYRK`, and products larger than the GPU's memory limits
- `FP128` symmetric eigensolver, refined from an `FP64` start
- Python package with `crtblas-run`, Windows library, Julia package
- `VK_KHR_cooperative_matrix`, used on NVIDIA GPUs
