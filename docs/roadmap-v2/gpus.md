# GPUs that are excluded today

Names of functions and files refer to `main` at `26f90d4`.

## What the library asks for

`crtblas_create` opens a GPU only if it has everything in this table (`query_device_info` and `device_capable` in `src/crtblas.cpp`).

| Requirement | What needs it | GPUs without it |
| --- | --- | --- |
| FP64 | FP64 products. FP128 uses it for one estimate only | Intel Iris Xe, UHD 7xx and Arc A-series. On Windows also Meteor Lake, Arrow Lake and Snapdragon. Most phones and small boards |
| Fast INT8 dot product | The split and the matrix product | Most AMD GPUs before the RX 6000 series, NVIDIA before the GTX 10 series, Intel before Iris Xe |
| 64-bit integers | The split and the reconstruction | Raspberry Pi 5 |
| Vulkan 1.3 | Only the dot product | On Windows: Radeon HD 7000, GeForce GTX 700 |

### Windows

From the newest reports on [vulkan.gpuinfo.org](https://vulkan.gpuinfo.org) in December 2026:

| GPU | What is missing | Report |
| --- | --- | --- |
| Intel Iris Xe | FP64 | [54537](https://vulkan.gpuinfo.org/displayreport.php?id=54537) |
| Intel UHD 770 | FP64 | [54152](https://vulkan.gpuinfo.org/displayreport.php?id=54152) |
| Intel Arc A770 | FP64 | [54163](https://vulkan.gpuinfo.org/displayreport.php?id=54163) |
| Intel Arc Graphics (Meteor Lake) | FP64 | [54534](https://vulkan.gpuinfo.org/displayreport.php?id=54534) |
| Intel Arc 140T (Arrow Lake) | FP64 | [52487](https://vulkan.gpuinfo.org/displayreport.php?id=52487) |
| Snapdragon X1, X2 | FP64, and an ARM64 build of the library | [54461](https://vulkan.gpuinfo.org/displayreport.php?id=54461), [49917](https://vulkan.gpuinfo.org/displayreport.php?id=49917) |
| Radeon RX 580 | Fast dot product | [40823](https://vulkan.gpuinfo.org/displayreport.php?id=40823) |
| Radeon RX Vega | Fast dot product | [37804](https://vulkan.gpuinfo.org/displayreport.php?id=37804) |
| Radeon RX 5700 XT | Fast dot product | [42490](https://vulkan.gpuinfo.org/displayreport.php?id=42490) |
| GeForce GTX 970 | Fast dot product | [45712](https://vulkan.gpuinfo.org/displayreport.php?id=45712) |
| Intel UHD 630 | Fast dot product | [54501](https://vulkan.gpuinfo.org/displayreport.php?id=54501) |
| Radeon HD 7900 series | Dot product and Vulkan 1.3 | [18453](https://vulkan.gpuinfo.org/displayreport.php?id=18453) |
| GeForce GTX 780 Ti | Dot product and Vulkan 1.3 | [36125](https://vulkan.gpuinfo.org/displayreport.php?id=36125) |

The report of a GTX 1060 ([46857](https://vulkan.gpuinfo.org/displayreport.php?id=46857)) has everything, so this card should work today.

### Linux

From the source code of Mesa 27.0.0-devel:

| GPU | Driver | What is missing |
| --- | --- | --- |
| Radeon HD 7700 to R9 Fury, RX 400 and 500, RX Vega, RX 5600 and 5700, graphics of Ryzen 2000 to 5000, BC-250 | RADV | Fast dot product |
| Intel Tiger Lake to Raptor Lake, DG1, Arc A-series | ANV | FP64 |
| Intel Skylake to Comet Lake, and Broadwell | ANV, HASVK | Fast dot product |
| Intel Ice Lake | ANV | FP64 and fast dot product |
| GeForce GTX 750 to GTX 10 | NVK | Fast dot product. The open driver also cannot raise the clocks of the GTX 900 and 10 series |
| Adreno 750, 8xx and X2 | Turnip | FP64 |
| Adreno 740 and X1 | Turnip | FP64 and fast dot product |
| Mali of the Valhall generation and newer, for example in the RK3588 | PanVK | FP64 |
| Apple M1 and M2 | HoneyKrisp | FP64 and fast dot product |
| Raspberry Pi 5 | V3DV | FP64 and 64-bit integers |

The Steam Deck should work today (not tested). For Apple's own system, see [Macs](other-hardware.md#macs).

## FP128 without FP64

`shaders/reconstruct_f128.comp` uses FP64 in one place. It adds 34 fractions to find out which multiple of the product of all moduli it has to subtract. The scale rule keeps the true sum within 0.19 of a whole number, and the error of FP32 is below 0.0001. So FP32 gives the same whole number and the same bits.

[`fp128-without-fp64.patch`](prototypes/patches/fp128-without-fp64.patch) uses FP32 there. It also

- opens GPUs without FP64, and prefers GPUs with FP64 in the automatic choice
- returns `CRTBLAS_ERR_FALLBACK` from the FP64 functions on such GPUs and leaves C unchanged
- adds `CRTBLAS_TEST_NO_FP64=1`, which treats every GPU as if it had no FP64. This makes the new path testable on any GPU.

**Tested on a GPU without FP64:** on an Apple M2, through MoltenVK, all FP128 edge cases and exact tests pass, and so does the comparison with exact integers up to K = 2048. `crtblas_dgemm` returns `CRTBLAS_ERR_FALLBACK` there and leaves C unchanged.

With the switch, the exact FP128 tests and the FP128 edge cases also pass on an RTX 4070 Ti SUPER, a GTX 1080, the graphics unit of a Ryzen 7000 and an Intel Iris Plus 655. The eigensolver was checked on the second and the third. The speed is the same on the NVIDIA cards. The Ryzen graphics get slightly faster, from 18.1 to 19.1 GFLOPS at N = 1024.

Still to do:

1. Test with Intel's Windows driver on an Iris Xe, UHD 7xx or Arc A-series. These are the GPUs that gain the most, and no such computer was available. With Intel's Linux driver, the shaders work on the Iris Plus 655.
2. `usable` in `python/crtblas/__init__.py` and `julia/src/CrtBLAS.jl` still asks for FP64. Users will want to see FP64 and FP128 separately.
3. Update the requirements in the main `README.md`.
4. [Limit the time of one GPU job](library.md#limit-the-time-of-one-gpu-job), because many of these GPUs are slow.
5. For Snapdragon and small boards, build for ARM64. `src/crtblas.cpp` and `examples/fp128_eigen.hpp` use `__float128`, which GCC does not have on ARM. [`no-float128.patch`](prototypes/patches/no-float128.patch) replaces it in the library: with `long double` on ARM64 Linux (not tested), and with a small class on Macs (tested).

**Expected speed (estimated).** FP128, matrix product step only: 50 to 120 GFLOPS on Iris Xe with 96 units and 400 to 1000 on an Arc A770. This assumes 20 to 50% of the peak INT8 rate. The three tested GPUs with a fast dot product reach 19 to 65%. The only Intel GPU tested so far stays below 20% of its peak with similar kernels, so the lower numbers are more likely.

## FP128 with an emulated dot product

A driver with Vulkan 1.3 can compute the INT8 dot product even if the GPU has no instruction for it. It then uses several ordinary instructions. `query_device_info` refuses such GPUs, unless `CRTBLAS_ALLOW_SOFT_DP4A=1` is set, which exists for tests on Mesa's CPU driver.

On an Intel Iris Plus 655 (2018) and an Apple M2, all tests pass with this setting. The speed of complete products at N = 1024:

| GPU | Format | `crtblas` with the emulated dot product | Without `crtblas` |
| --- | --- | --- | --- |
| Apple M2 | FP128 | 11 GFLOPS | 0.35 GFLOPS, plain loop on all cores |
| Iris Plus 655 | FP128 | 4.4 GFLOPS | 0.2 GFLOPS, plain `__float128` loop on all cores |
| Iris Plus 655 | FP64 | 10 GFLOPS | 57 GFLOPS, the GPU's own FP64 |

So these GPUs should be accepted for FP128, but not for FP64, and the automatic choice should prefer every other GPU. That takes only a few lines and no new kernels. It would open all GPUs in the tables above that miss only the fast dot product.

## 13-bit channels

A GPU without the INT8 dot product can still multiply and add ordinary integers. It then does one product per instruction instead of four, but the residues can be larger. With moduli up to 8191, FP64 needs 10 channels instead of 16, and FP128 needs 20 instead of 34.

**Measured** with [`gpu_bench.cpp`](prototypes/gpu_bench.cpp), matrix product step only, N = K = 2048, in GFLOPS for FP64 / FP128:

| GPU | Dot product, tile 64 (today) | Dot product, best tile | 13-bit integers | FP32 with 10 bits |
| --- | --- | --- | --- | --- |
| GTX 1080 | 699 / 329 | 711 / 335 | 393 / 197 | 288 / 144 |
| RTX 4070 Ti SUPER, without its matrix units | 2149 / 1011 | 2325 / 1094 | 1522 / 761 | 1121 / 561 |
| Graphics of a Ryzen 7000 (2 units) | 61 / 29 | 91 / 43 | 32 / 16 | 21 / 11 |
| Intel Iris Plus 655 | 11 / 5, emulated | 11 / 5, emulated | 15 / 8 | 13 / 7 |
| Apple M2, through MoltenVK | 24 / 11, emulated | 33 / 15, emulated | 79 / 39 | 69 / 34 |

All kernels gave exact results. On the first three GPUs, the integer kernels were also checked at the largest K of the library.

**Old integrated graphics are not worth new kernels.** On the Iris Plus 655, they reach 8 GFLOPS in FP128, and the four processor cores on the same chip reach 19 with the [CPU kernels](cpu.md). The GPU stays below 20% of its peak, probably because its shared memory is slow. Even at its full peak (44 GFLOPS), it would only be about twice as fast as the processor. So this work is for discrete cards.

**Estimated** for GPUs that need this step, from their peak rates and the share that the tested GPUs of the same vendor reach (57% on AMD, 45% on NVIDIA):

| GPU | FP64 | FP128 | Native FP64, peak |
| --- | --- | --- | --- |
| Radeon HD 7970 | 215 | 110 | 950 |
| Radeon RX 580 | 350 | 175 | 390 |
| Radeon RX Vega 64 | 720 | 360 | 790 |
| Radeon RX 5700 XT | 555 | 280 | 610 |
| GeForce GTX 980 | 225 | 110 | 155 |

So AMD cards gain only FP128, because their native FP64 is already as fast. On the GTX 750 to 900 series, FP64 gains too.

These estimates can be far off, as the Iris Plus shows. Run `gpu_bench` on a real card before writing the rest.

### What has to be written

1. **Moduli.** FP64: 8191, 8190, 8189, 8179, 8173, 8171, 8167, 8161, 8159 and 8153. FP128: the same and 8149, 8147, 8143, 8137, 8131, 8123, 8119, 8117, 8111 and 8101. Both products are larger than today's. Keep `choose_scale_bits` and `choose_scale_bits_f128` as they are, because the result has the same bits only with the same scale.
2. **Split.** `split_matrix.comp` and `split_f128.comp` compute residues with the dot product. The new version can cut the scaled integer into 16-bit pieces, multiply each by 2^(16 i) mod m, add them and take one remainder. Even the 8 pieces of FP128 fit into an unsigned 32-bit sum (8 × 65,535 × 8,190 < 2^32). Two residues go into one 32-bit word.
3. **Matrix product.** [`gpu_kernels.py`](prototypes/gpu_kernels.py) writes the kernels. Start with unsigned residues (`madu`). On the Ryzen graphics, signed ones (`mads`) are more than three times slower, and on the NVIDIA cards the difference is below 10%. The sums are reduced at the end and need only 16 bits.
4. **Reconstruction.** The 44-bit limbs of `reconstruct_f128.comp` have enough room for 13-bit residues. The 19-bit limbs of `reconstruct.comp` do not: use 64-bit integers there as well.
5. **Error check of the `ACCURATE` mode.** Its extra channel (number 16) is not a residue and needs the full 32-bit sum.
6. **Choice of the kernel.** Time each kernel when the GPU is opened and keep the fastest. `coopmat_is_faster` on `feat/khr-coopmat` does this for two kernels. An environment variable should force each kernel for tests.
7. **No Vulkan 1.3.** Only the dot product needs it. Compile the new shaders with `--target-env vulkan1.1`, and use the Vulkan 1.3 structures only if the driver has them. This adds the Radeon HD 7000 and GeForce GTX 700 on Windows.

Apple GPUs need a different kernel, because their integer multiply-adds are slow. See [Macs](other-hardware.md#macs).

### How to test it

- All kernels run on every GPU, so most of the work needs no old card. Force each kernel and run `make check`, the exact tests and `fp128_exact_check.py`.
- The results must have the same bits as those of the dot product on the same GPU.
- For the speed, an RX 580 or RX 570 is a good first card. Among the GPUs that need this step, they are some of the most common ones in the [Steam survey](https://store.steampowered.com/hwsurvey/videocard/) (0.56% and 0.36% in November 2026).

## FP64 products without FP64 hardware

Some GPUs cannot compute FP64 at all, and `crtblas` could give it to them. This is interesting mostly for the Arc A-series: on paper, an A770 would reach 850 to 2150 GFLOPS. Iris Xe would reach 100 to 260, which is about what the CPU next to it can do.

| FP64 is used in | For | Replacement |
| --- | --- | --- |
| `split_matrix.comp` | Reading the bits | Read the matrix as `uvec2` |
| `reconstruct.comp` | The multiple to subtract | FP32, as in FP128. The true sum stays within 0.22 of a whole number |
| `reconstruct.comp` | Rounding and output | Integers. Since `26f90d4`, the shader already writes the bits this way if alpha = 1 and beta = 0 |
| `reconstruct.comp` | alpha and beta | Start with alpha = ±1 and beta = 0, and leave the rest to the CPU, as FP128 does |
| `reconstruct.comp` | Error check of the `ACCURATE` mode | Compare integers. All values in the check are sums of 32-bit integers |

This needs a second version of both shaders, for example through a `#define`. A shader that contains `double` anywhere is not allowed on these GPUs, even if that code never runs.

## No 64-bit integers

The GPU of the Raspberry Pi 5 has a fast INT8 dot product, but no 64-bit integers. [`web/crtblas-webgpu.js`](../../web/crtblas-webgpu.js) already computes FP64 and FP128 with 32-bit integers and FP32 only, with the same bits as the `fast` mode. Its shaders could be translated from WGSL to GLSL.

This is last in the order for a reason: on paper, the CPU of the Raspberry Pi 5 computes INT8 dot products about twice as fast as its GPU. An ARM version of the [CPU backend](cpu.md) would help more there.
