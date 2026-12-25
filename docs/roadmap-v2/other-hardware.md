# Other hardware

The method fits every unit that multiplies small integers and returns **exact 32-bit sums**. That is the first thing to check. Many AI chips only return results rounded to 8 bits, and those are useless here.

## Macs

Measured on an Apple M2 with 4 fast and 4 small CPU cores and 10 GPU cores. FP128, matrix product step only, N = 2048, all results exact:

| Way | GFLOPS |
| --- | --- |
| `crtblas` through [MoltenVK](https://github.com/KhronosGroup/MoltenVK), which translates Vulkan to Metal | 11 |
| The best [13-bit kernel](gpus.md#13-bit-channels) through MoltenVK | 39 |
| CPU with 8-bit residues (`sdot`) | 60 |
| [New Metal kernel](prototypes/metal_bench.swift) with FP32 and 10-bit residues | 75 |

- **The library already works there** with [two patches](prototypes/README.md#the-library-on-a-mac), and all FP128 tests pass. FP64 is not possible yet, because Apple GPUs don't have it.
- **Apple GPUs are slow with integers.** They do 0.44 trillion integer multiply-adds per second, and 1.54 trillion in FP32. So FP32 with 10-bit residues is the right choice, with 26 channels for FP128. The new kernel reaches 0.97 trillion and Apple's own FP32 product 1.33, so up to 100 GFLOPS may be possible.
- **The CPU version should come first.** On a small chip it is almost as fast as the GPU, it needs neither MoltenVK nor Metal, and it is planned anyway.
- **A Metal version pays off on large chips.** A Max chip has three to four times as many GPU cores as the M2, but only two to three times as many fast CPU cores. Estimated from the M2 and the peak FP32 rates: 220 GFLOPS on an M1 Max and 280 on an M2 Max. The M5 has INT8 matrix units in its GPU, see below.
- **A good start for it** are the shaders of the [web demo](../../web/crtblas-webgpu.js), which use neither FP64 nor 64-bit integers.

The speeds on the rest of this page were not measured with `crtblas`. They are calculated from numbers that others published: 2 × (INT8 multiply-adds per second) / 34 for FP128, and / 16 for FP64. They leave out the split and the reconstruction.

## Worth a try

| Hardware | Exact 32-bit sums | FP128, calculated | Programmed with |
| --- | --- | --- | --- |
| Apple M5 GPU | Yes, `matmul2d` in Metal takes INT8 matrices and returns INT32 | 2600 GFLOPS on an M5 Max, and 5500 in FP64 | Metal, from macOS 26 on |
| Apple M4 CPU | Yes, `SMOPA` instruction of its matrix unit (SME) | 120 GFLOPS | C and assembly |
| Intel Xeon with AMX | Yes | 60 GFLOPS per core and GHz | C |
| NPU of the RK3588 (Orange Pi 5, Rock 5) | Yes, mode `INT8_MM_INT8_TO_INT32` | 46 GFLOPS | Rockchip's library, or the open Linux driver `rocket` |
| NPU in AMD Ryzen AI | Yes, `mlir-aie` has kernels from INT8 and INT16 to INT32 | No reliable measurement found | `mlir-aie` |
| Google TPU | Yes, Google's `aqt` library uses such products | Not calculated | JAX |

- **Apple M5** is the most interesting one. Apple GPUs have no FP64 at all, so both formats would be new there. The speed comes from [measurements of one user](https://github.com/Samuel-Tucker/m5-max-128gb-physics): 4096 × 4096 × 4096 in 1.57 ms. [A pull request for Metal.jl](https://github.com/JuliaGPU/Metal.jl/pull/780) shows how to call the unit. It needs a Metal version of the library, which `ROADMAP.md` on `feat/khr-coopmat` already lists as a possible separate project. That entry was written with the M2 in mind, and the M5 changes the picture.
- **Apple M4:** the matrix unit of its CPU looks like a better target than the GPU, and it would be part of the [CPU backend](cpu.md). The GPUs of the M1 to M4 have no such unit. The speed is calculated from [measurements by the University of Jena](https://scalable.uni-jena.de/opt/sme/micro.html).
- **Intel AMX** can be rented in most clouds. On paper, a few cores are enough to pass a GTX 1080 in FP128. A paper on FP64 products with AMX ([arXiv 2609.04663](https://arxiv.org/abs/2609.04663)) works with reduced accuracy and does not cover FP128.
- **RK3588:** the speed comes from the [benchmarks of `rk-llama.cpp`](https://github.com/Mojo24x7/rk-llama.cpp) (1024 × 768 × 2048 in 2.06 ms). The GPU of the same chip becomes usable once [FP128 works without FP64](gpus.md#fp128-without-fp64).

## Not worth the time

- **NVIDIA CMP mining cards:** cheap, but their INT8 dot product is slowed down about 16 times ([llama.cpp issue 24616](https://github.com/ggml-org/llama.cpp/issues/24616)).
- **NPUs that only return rounded 8-bit results.**
- **Separate CUDA, HIP or OpenCL versions.** Vulkan reaches the same units, and every version has to be tested and maintained.
- **Racing the vendors in FP64 on new GPUs.** See the next section.

## What the vendors cover

| GPUs | FP64 emulation by the vendor | `crtblas` |
| --- | --- | --- |
| GeForce RTX 30, 40, 50 | cuBLAS, from CUDA 13.0 update 2 on | Works, tested on an RTX 4070 Ti SUPER |
| GeForce GTX 10, GTX 16, RTX 20 | None | GTX 10 works. The others should, but were not tested |
| Radeon RX 7000, RX 9000 and the newest Ryzen graphics | hipBLASLt | Should work, not tested |
| Radeon RX 6000 | None | Should work. Tested on Ryzen 7000 graphics, which are of the same generation |
| Older Radeon cards | None | [FP128 with an emulated dot product](gpus.md#fp128-with-an-emulated-dot-product), later [13-bit channels](gpus.md#13-bit-channels) |
| Intel Arc B-series | None found, but there is a research project, [OS2-Xe](https://github.com/MacraMacra/OS2-Xe) | Should work, not tested |
| Intel Arc A-series, Iris Xe, UHD 7xx | None found | [FP128 without FP64](gpus.md#fp128-without-fp64), later [FP64 products](gpus.md#fp64-products-without-fp64-hardware) |

The GTX 10, GTX 16 and RTX 20 series alone are 11.9% of all graphics cards in the [Steam survey](https://store.steampowered.com/hwsurvey/videocard/) of November 2026. NVIDIA's emulation leaves all of them out.

[GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) is an open library with a similar method for NVIDIA and AMD, with CUDA and ROCm. It does FP64 but not FP128.

For true FP128, a search in December 2026 found no other library that multiplies matrices on a GPU. The closest one is [MPLAPACK](https://arxiv.org/abs/2109.13406). With CUDA, it multiplies double-double numbers: pairs of FP64 numbers with about 32 digits, while FP128 has 34 and a much larger range. Its manual reports 400 to 600 GFLOPS on the NVIDIA A100 and V100. These data center GPUs have fast FP64. Gaming GPUs don't, so double-double should be far slower there (not tested). For true FP128, MPLAPACK reports 2.5 GFLOPS on a CPU with 32 cores.

## Sources

- cuBLAS, list of supported GPUs: [documentation](https://docs.nvidia.com/cuda/cublas/), [CUDA 13.0 overview](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0)
- hipBLASLt: [FP64 emulation](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/fp-emulation.html)
- Intel AMX, 2048 INT8 operations per core and cycle: [Intel at Hot Chips 2021](https://edc.intel.com/content/www/us/en/products/performance/benchmarks/hot-chips-2021)
- AMD NPU kernels: [mlir-aie](https://github.com/Xilinx/mlir-aie)
- Google: [aqt](https://github.com/google/aqt)
- RK3588 NPU: [notes on the hardware](https://github.com/gregordinary/rockchip-npu-notes)
- Papers on the method: [2504.08009](https://arxiv.org/abs/2504.08009) (the original), [2602.02549](https://arxiv.org/abs/2602.02549) (error analysis), [2610.26945](https://arxiv.org/abs/2610.26945) (OS2-Xe)
