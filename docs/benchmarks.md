# Benchmarks

Tested on a Ryzen 7800X3D (16-thread) host:
- **RTX 4070 Ti SUPER, cooperative matrices in sections 1 and 2:** Windows 11, NVIDIA driver 621.47, commit `2e44da7` (0.5.0). Each time is the median of 3 program runs. Each run takes the median of 5 GPU timestamps and 5 whole calls with transfers, and times one CPU quad-precision product per size. Speedups use the median throughput of each implementation.
- **RTX 4070 Ti SUPER, DP4A in section 2 and results in 4b and 5:** same system, commit `130fc7e`. GPU times are medians of 5 runs in section 2 and 3 runs in 4b and 5. The DP4A time with transfers in section 2 and products in 4c except `ZGEMM` use version 0.4.2.
- **GTX 1080 (150 W power limit):** Ubuntu 22.04, NVIDIA driver 580.196.07, commit `4cf0681`. GPU times are GPU timestamps (median of 7 iterations at `N ≤ 2048`, 5 at `N = 4096`, and 10 in 4b).
- **Everything else** (AMD iGPU, sections 3 and 4a on RTX 4070, and the OpenBLAS timings in 4b): Ubuntu 22.04, NVIDIA driver 580.196.07, Mesa RADV 23.2.1, measured on an earlier version.

All GPUs verified **0 raw INT32 sum mismatches** and **0 raw output bit differences** (64-bit & 128-bit) against the Python CPU CRT oracles.

## 1. IEEE-754 `FP128` Quad-Precision `QGEMM` (34-Channel Ozaki-II vs. 16-Thread CPU `__float128`)

| GPU | Path | `N` | CPU `__float128` (16T) | GPU `FP128` | Effective `FP128` | Speedup vs. CPU | E2E (w/ PCIe) | Max Diff vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 256 | 56.68 ms (0.59 GF) | **0.051 ms** | **660 GFLOPS** | **1,115×** | 0.390 ms (145×) | `2.5e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 450.67 ms (0.60 GF) | **0.177 ms** | **1.52 TFLOPS** | **2,549×** | 0.996 ms (452×) | `5.9e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | — | **0.912 ms** | **2.36 TFLOPS** | — | 3.883 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | — | **4.554 ms** | **3.77 TFLOPS** | — | 14.133 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | — | **29.057 ms** | **4.73 TFLOPS** | — | 64.670 ms | — |
| **GTX 1080** (Pascal) | Universal DP4A | 256 | 52.53 ms (0.64 GF) | **0.325 ms** | **103 GFLOPS** | **162×** | 1.970 ms (27×) | `2.5e-32` |
| **GTX 1080** (Pascal) | Universal DP4A | 512 | 397.02 ms (0.68 GF) | **1.420 ms** | **189 GFLOPS** | **280×** | 7.328 ms (54×) | `5.9e-32` |
| **GTX 1080** (Pascal) | Universal DP4A | 1024 | — | **8.434 ms** | **255 GFLOPS** | — | 31.866 ms | — |
| **GTX 1080** (Pascal) | Universal DP4A | 2048 | — | **61.275 ms** | **280 GFLOPS** | — | 151.084 ms | — |
| **GTX 1080** (Pascal) | Universal DP4A | 4096 | — | **530.492 ms** | **259 GFLOPS** | — | 891.754 ms | — |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A | 512 | 362.69 ms (0.74 GF) | **20.857 ms** | **12.9 GFLOPS** | **17.4×** | 23.125 ms (15.7×) | `5.5e-32` |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A | 1024 | — | **118.076 ms** | **18.2 GFLOPS** | — | 126.679 ms | — |

Catastrophic cancellation test (`10^16 + π - 10^16`):
- Native `FP64` relative error: **`2.73e-01`** (27% wrong — total digit loss)
- `crtblas_qgemm` (`FP128`) relative error: **`1.29e-21`** (21 decimal digits preserved after cancelling $10^{16}$)

## 2. IEEE-754 `FP64` Double-Precision `DGEMM` (16-Channel Ozaki-II vs. Vulkan Native FP64)

| GPU | Path | `N` | Native FP64 | Ozaki-II GPU | Effective FP64 | Speedup vs. Native | End-to-End (w/ PCIe) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 0.390 ms (688 GF) | **0.076 ms** | **3.53 TFLOPS** | **5.13×** | 0.521 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | 3.072 ms (699 GF) | **0.450 ms** | **4.78 TFLOPS** | **6.83×** | 2.069 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | 24.746 ms (694 GF) | **2.109 ms** | **8.15 TFLOPS** | **11.73×** | 7.553 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | 195.214 ms (704 GF) | **14.245 ms** | **9.65 TFLOPS** | **13.70×** | 34.008 ms |
| **RTX 4070 Ti SUPER** (Ada) | Universal DP4A (`NO_COOPMAT=1`) | 2048 | 25.225 ms (681 GF) | **9.117 ms** | **1.88 TFLOPS** | **2.77×** | 14.087 ms |
| **GTX 1080** (Pascal) | Universal DP4A (no Tensor Cores) | 512 | 1.395 ms (192 GF) | **0.619 ms** | **434 GFLOPS** | **2.25×** | 3.027 ms |
| **GTX 1080** (Pascal) | Universal DP4A (no Tensor Cores) | 1024 | 10.357 ms (207 GF) | **3.696 ms** | **581 GFLOPS** | **2.80×** | 13.160 ms |
| **GTX 1080** (Pascal) | Universal DP4A (no Tensor Cores) | 2048 | 70.479 ms (244 GF) | **27.857 ms** | **617 GFLOPS** | **2.53×** | 66.384 ms |
| **GTX 1080** (Pascal) | Universal DP4A (no Tensor Cores) | 4096 | 565.962 ms (243 GF) | **244.987 ms** | **561 GFLOPS** | **2.31×** | 401.084 ms |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A (`v_dot4_i32_i8`) | 1024 | 63.741 ms (33.7 GF) | **52.942 ms** | **40.6 GFLOPS** | **1.20×** | 56.237 ms |

### Matrix Units on an AMD GPU

The integrated Radeon 780M of a Ryzen 7 PRO 8700GE (RDNA 3, Ubuntu 24.04, Mesa RADV 25.2.8), December 2026. Both shaders took turns in the same program, with `CRTBLAS_ACCURACY_FAST`. The times are medians of 7 GPU timestamps, and the results had the same bits. crtblas chooses the matrix units by itself here.

| Type | `N` | INT8 products: DP4A | Matrix units | All GPU steps: DP4A | Matrix units |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FP64` | 256 | 0.292 ms | **0.187 ms** (1.6×) | 0.972 ms | **0.860 ms** (1.1×) |
| `FP64` | 512 | 2.090 ms | **1.141 ms** (1.8×) | 3.985 ms | **3.040 ms** (1.3×) |
| `FP64` | 1024 | 16.257 ms | **8.550 ms** (1.9×) | 22.695 ms | **14.995 ms** (1.5×) |
| `FP64` | 2048 | 101.064 ms | **62.469 ms** (1.6×) | 117.603 ms | **80.905 ms** (1.5×) |
| `FP128` | 256 | 0.639 ms | **0.358 ms** (1.8×) | 2.192 ms | **1.928 ms** (1.1×) |
| `FP128` | 512 | 5.340 ms | **2.653 ms** (2.0×) | 9.994 ms | **7.297 ms** (1.4×) |
| `FP128` | 1024 | 37.776 ms | **19.691 ms** (1.9×) | 52.126 ms | **36.199 ms** (1.4×) |

## 3. Zero-Code-Change NumPy (`LD_PRELOAD`) at `4096 × 4096`

| Configuration | Wall Time | Effective Throughput |
| --- | ---: | ---: |
| Stock NumPy (Ryzen 7800X3D, AVX-512 OpenBLAS) | 303.32 ms | 453 GFLOPS |
| Stock NumPy + `LD_PRELOAD=build/libcrtblas_shim.so` (RTX 4070 Ti SUPER) | **78.11 ms** | **1.76 TFLOPS** (**3.88×** speedup E2E) |

## 4. Real-World Scientific Workload: Quantum Chemistry (`PySCF`)

Reproducible scripts: [`benchmarks/bench_pyscf_qc.py`](../benchmarks/bench_pyscf_qc.py) (end-to-end unmodified PySCF via `LD_PRELOAD`) and [`benchmarks/bench_pyscf_gpu_vs_gpu.py`](../benchmarks/bench_pyscf_gpu_vs_gpu.py) (GPU-resident real PySCF DF-MP2 contractions `L_i^T @ L_j` vs. **NVIDIA cuBLAS 12.9** `cublasDgemm_v2` and Vulkan Native FP64; it does not load cuBLAS 13, so the RTX 4070 table in 4b was measured with a separate C++ harness on the same tensors).

### 4a. Unmodified PySCF End-to-End (`LD_PRELOAD`, zero code changes) vs. 16-Thread AVX-512 OpenBLAS

Run with `CRTBLAS_DEVICE=4070 CRTBLAS_ACCURACY=fast` (Ryzen 7800X3D 16-thread OpenBLAS baseline; chemical accuracy = $1.6 \times 10^{-3}\text{ Ha} = 1.0\text{ kcal/mol}$):

| Molecule / Basis | Atoms / AOs | Offloaded | CPU DF-MP2 | `crtblas` 4070 DF-MP2 | **DF-MP2 Speedup** | Full Pipeline (RHF+MP2) | $\|\Delta E\|$ (Ha) | $\|\Delta E\|$ (kcal/mol) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naphthalene** ($\text{C}_{10}\text{H}_8$) / `cc-pVQZ` | 18 / 790 | 1.40 TF | 4.25 s | **2.81 s** | **1.51×** | 25.44 s → 26.68 s (0.95×) | `1.48e-12` | `9.27e-10` |
| **Anthracene** ($\text{C}_{14}\text{H}_{10}$) / `cc-pVQZ` | 24 / 1,070 | 5.42 TF | 15.83 s | **7.78 s** | **2.03×** | 70.72 s → **58.52 s** (**1.21×**) | `7.96e-13` | `4.99e-10` |
| **Coronene** ($\text{C}_{24}\text{H}_{12}$) / `def2-TZVP` | 36 / 816 | 6.33 TF | 19.36 s | **9.15 s** | **2.12×** | 66.65 s → **50.88 s** (**1.31×**) | `2.27e-13` | `1.43e-10` |
| **Ovalene** ($\text{C}_{32}\text{H}_{14}$) / `def2-TZVP` | 46 / 1,076 | **23.95 TF** | 70.93 s | **28.05 s** | **2.53×** | 228.49 s → **167.21 s** (**1.37×**) | `2.05e-12` | `1.28e-09` |

Additional unmodified PySCF runs:
- **Gold-standard `CCSD(T)` (`Naphthalene / cc-pVDZ`, 7.29 TFLOPs offloaded):** CCSD `83.64 s → 74.07 s` (**1.13×**), $|\Delta E_{\text{CCSD}}| = 1.0 \times 10^{-12}\text{ Ha}$, $|\Delta E_{\text{(T)}}| = 0.0\text{ Ha}$ (12 digits exact).
- **GTX 1080 on `Coronene / def2-TZVP` (6.37 TFLOPs offloaded):** DF-MP2 `24.90 s` vs. `19.48 s` on 16-thread Zen 4 AVX-512 (`0.78×`, $|\Delta E| = 7.96 \times 10^{-13}\text{ Ha}$).

### 4b. Direct GPU-vs-GPU: `crtblas` Ozaki-II vs. NVIDIA cuBLAS & Vulkan Native FP64

Measured GPU-resident on real PySCF DF-MP2 3-center MO integral slices $L_i^T L_j$ (producing exact $(ia|jb)$ blocks):

**RTX 4070 Ti SUPER** (Ada, `CoopMat`) vs. **cuBLAS 13.11**, which has its own Ozaki-style FP64 emulation (opt-in):

| Molecule / Basis | Contraction Shape (`pairs`) | cuBLAS 13.11 Native FP64 | cuBLAS 13.11 Emulated (55-bit) | Vulkan Native FP64 | **`crtblas` Ozaki-II** | **vs. cuBLAS Native** | **vs. cuBLAS Emulated** | **vs. CPU (16T)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naphthalene / `cc-pVQZ` | `756×756×1468` (300) | 536 GF (`3.13 ms`) | 3,589 GF (`0.47 ms`) | 673 GF (`2.49 ms`) | **4,257 GF (`0.39 ms`)** | **7.94×** | **1.19×** | **8.19×** |
| Coronene / `def2-TZVP` | `737×737×2016` (1,485) | 495 GF (`4.43 ms`) | 3,609 GF (`0.61 ms`) | 642 GF (`3.41 ms`) | **4,598 GF (`0.48 ms`)** | **9.29×** | **1.28×** | **9.03×** |
| Anthracene / `cc-pVQZ` | `1023×1023×1994` (561) | 615 GF (`6.79 ms`) | 5,336 GF (`0.78 ms`) | 696 GF (`6.00 ms`) | **5,438 GF (`0.77 ms`)** | **8.84×** | 1.02× | **11.0×** |
| Ovalene / `def2-TZVP` | `971×971×2652` (2,556) | 571 GF (`8.76 ms`) | 4,678 GF (`1.07 ms`) | 670 GF (`7.47 ms`) | **5,456 GF (`0.92 ms`)** | **9.56×** | **1.17×** | **10.0×** |

Relative Frobenius error against a double-double (~32-digit) reference product:

| Molecule / Basis | cuBLAS 13.11 Native FP64 | cuBLAS 13.11 Emulated (55-bit) | **`crtblas` Ozaki-II** |
| --- | ---: | ---: | ---: |
| Naphthalene / `cc-pVQZ` | `1.13e-15` | `1.02e-16` | **`1.07e-16`** |
| Coronene / `def2-TZVP` | `1.40e-15` | `8.90e-17` | **`8.84e-17`** |
| Anthracene / `cc-pVQZ` | `1.36e-15` | `9.14e-17` | **`8.84e-17`** |
| Ovalene / `def2-TZVP` | `7.63e-16` | `9.60e-17` | **`1.83e-16`** |

- **Square random matrices favor cuBLAS's emulation:** it is 15–25% faster than `crtblas` from `N = 1024` up (10.7 vs. 9.3 TFLOPS at `N = 4096`) and level at `N = 512`.
- **How cuBLAS was run:** under WSL2 on the same card and driver, timed with CUDA events over queued back-to-back calls. The emulated column excludes fixed per-batch overhead, which favors cuBLAS. Emulation used `cublasGemmEx` with `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`, math mode `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`, `CUBLAS_EMULATION_STRATEGY_EAGER`, `CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT=55` and `CUBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK=0`.
- **Dynamic precision:** without the fixed 55-bit setting, cuBLAS's emulation ran at about native FP64 speed on three of these four molecules (2,302 GF on Anthracene).

**GTX 1080 and AMD iGPU** vs. **cuBLAS 12.9** (errors here are relative to CPU OpenBLAS, so they include OpenBLAS's own rounding error and are not comparable with the table above):

| Molecule / Basis | Contraction Shape (`pairs`) | NVIDIA cuBLAS 12.9 FP64 | Vulkan Native FP64 | **`crtblas` Ozaki-II** | **vs. cuBLAS 12** | **vs. CPU (16T)** | Rel. Frob. Err (cuBLAS → `crtblas`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **GTX 1080** (Pascal, `DP4A`) | | | | | | | |
| Naphthalene / `cc-pVQZ` | `756×756×1468` (300) | 250 GF (`6.70 ms`) | 201 GF (`8.34 ms`) | **605 GF (`2.77 ms`)** | **2.42×** | **1.22×** | `5.22e-16` → **`4.59e-16`** |
| Coronene / `def2-TZVP` | `737×737×2016` (1,485) | 231 GF (`9.48 ms`) | 185 GF (`11.81 ms`) | **450 GF (`4.86 ms`)** | **1.95×** | 0.92× | `4.85e-16` → **`5.24e-16`** |
| Anthracene / `cc-pVQZ` | `1023×1023×1994` (561) | 233 GF (`17.88 ms`) | 208 GF (`20.05 ms`) | **579 GF (`7.20 ms`)** | **2.48×** | **1.07×** | `1.34e-15` → **`4.93e-16`** |
| Ovalene / `def2-TZVP` | `971×971×2652` (2,556) | 211 GF (`23.72 ms`) | 219 GF (`22.88 ms`) | **527 GF (`9.49 ms`)** | **2.50×** | 0.99× | `1.67e-15` → **`5.42e-16`** |
| **AMD Radeon iGPU** (RADV, 2 CU, `DP4A`) | | | | | | | |
| Anthracene / `cc-pVQZ` | `1023×1023×1994` (561) | — | 33.6 GF (`124.2 ms`) | **49.9 GF (`83.6 ms`)** | — | 0.10× (`1.49×` vs Vk) | `1.34e-15` → **`4.82e-16`** |

On **Ovalene** (12.78 TFLOPs of DF-MP2 contractions) on the RTX 4070 Ti SUPER, projected GPU-resident compute time drops from **22.40 s** (cuBLAS 13.11 native FP64) / **23.52 s** (16-thread AVX-512 CPU) to **2.34 s** (**9.56× faster than cuBLAS native**; cuBLAS's 55-bit emulation projects to 2.73 s), with **4× lower Frobenius error than native FP64** (`1.83e-16` vs. `7.63e-16`) because Ozaki-II accumulates all $K=2652$ products with exact integer arithmetic before a single final IEEE-754 rounding.

> **Practical accuracy note for Quantum Chemistry:** Symmetry-forbidden and long-range orbital elements in real quantum chemistry tensors are typically numerical noise at $10^{-18}\text{–}10^{-29}$ alongside $O(1)$ amplitudes (`spread = 62–95`). In `CRTBLAS_ACCURACY=accurate`, the adaptive exponent-spread guard detects those tiny entries and falls back (`1,644 / 1,644` calls on `naphthalene_qz`). Because PySCF itself screens integrals at $10^{-12}$ and physical amplitudes are well-conditioned, `CRTBLAS_ACCURACY=fast` (which retains NaN/Inf guards while letting sub-$2^{-56}$ noise quantize to zero) reproduces all DF-RHF, DF-MP2, CCSD, and CCSD(T) energies to **$2 \times 10^{-13}\text{–}2 \times 10^{-12}\text{ Ha}$** (~$10^9\times$ tighter than chemical accuracy).
>
> These refusals were counted with crtblas 0.1.0. Since then, `accurate` checks the result instead of only the inputs (see [Accuracy](accuracy.md)). It still refuses DF-MP2 products of naphthalene, but accepts the ones of a crystal RPA calculation.

### 4c. Other Programs (Estimates)

These have not been run end to end on the GPU. The programs ran on the CPU of the same computer under WSL2, which has no Vulkan driver for the RTX 4070 Ti SUPER. Products of the same sizes ran on the card under Windows, with random matrices, in `accurate` mode and including transfers.

| Program | Product | CPU | `crtblas` 4070 |
| --- | --- | ---: | ---: |
| NumPy `X.T @ X`, `X` is 6000 × 2000 | `DSYRK` | 61 ms | about 22 ms |
| NumPy `X.T @ X`, `X` is 8000 × 4000 | `DSYRK` | 309 ms | about 97 ms |
| GEMMA relatedness matrix, 4,000 samples, per 20,000 variants | `DGEMM` with `A = B` | 1,320 ms | 77 ms |
| PySCF crystal RPA, 1344 × 1344 × 6144 | `ZGEMM` | 210 ms | 50 ms |

- **NumPy:** it copies one half of the result to the other itself. The GPU column includes 11 ms and 60 ms for that and for allocating the result, measured on the CPU. The products alone took 11 ms and 37 ms.
- **PySCF crystal RPA:** the whole step takes about 65 s on the CPU for 16 silicon atoms and 40 frequencies, and an estimated 31–39 s with `crtblas`. In our runs, the CPU was much faster with `OPENBLAS_NUM_THREADS=7 OMP_NUM_THREADS=7` than with the default settings, so the comparison uses those. Crystal MP2 does not benefit, because PySCF cuts its products into pieces that are too small.
- **GEMMA 1.0 (development version):** 8,000 samples and 500,000 variants take about 7.5 minutes on the CPU, scaled up from 20,000 variants, and an estimated 3.7 minutes with `crtblas`. The release 0.98.5 gains only about 7%, because it spends most of its time in a single-threaded step.

Cholesky factorizations of a kernel matrix, as in Gaussian processes, in seconds. The CPU column is OpenBLAS 0.3.34 with 16 threads. The GPU column includes transfers, and the blocks that LAPACK factors on the CPU. This is the function that `crtblas-run` uses, called directly under Windows (best of 4 runs, the slower of both triangles).

| Rows | CPU | `crtblas` 4070 |
| ---: | ---: | ---: |
| 2,048 | 0.034 | 0.026 |
| 4,096 | 0.113 | 0.079 |
| 8,192 | 0.518 | 0.221 |
| 16,384 | 3.33 | 0.87 |

## 5. `FP128` Symmetric Eigensolver (Example)

[`examples/fp128_eigen.hpp`](../examples/fp128_eigen.hpp) computes all eigenvalues and eigenvectors of a dense symmetric `FP128` matrix. LAPACK computes an ordinary FP64 eigendecomposition on the CPU, then a few refinement steps, each made of four `crtblas_qgemm` products, bring it to `FP128` accuracy (method: Ogita & Aishima). It needs LAPACK; the `crtblas` library itself does not.

RTX 4070 Ti SUPER, matrices with known eigenvalues of magnitude up to 1:

| Eigenvalues | `N` | Total | FP64 LAPACK (CPU) | `crtblas_qgemm` (w/ PCIe) | Other CPU work | Max Eigenvalue Error: FP64 → **`FP128`** |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Random in `[-1, 1]` | 1024 | **0.28 s** | 0.18 s | 0.04 s | 0.06 s | `4.4e-16` → **`1.9e-34`** |
| Random in `[-1, 1]` | 2048 | **0.93 s** | 0.51 s | 0.20 s | 0.22 s | `1.1e-15` → **`1.9e-34`** |
| Random in `[-1, 1]` | 4096 | **3.97 s** | 2.23 s | 0.87 s | 0.88 s | `8.9e-16` → **`2.9e-34`** |
| `10^-25` to 1, log-spaced | 1024 | **0.49 s** | 0.23 s | 0.10 s | 0.16 s | `5.8e-16` → **`1.9e-34`** |
| `10^-25` to 1, log-spaced | 2048 | **1.90 s** | 0.71 s | 0.56 s | 0.64 s | `5.1e-16` → **`9.6e-35`** |
| `10^-25` to 1, log-spaced | 4096 | **7.47 s** | 2.79 s | 2.09 s | 2.59 s | `4.4e-16` → **`1.9e-34`** |

On the **GTX 1080**, the `crtblas_qgemm` refinement portion takes **0.20 s** (`N = 1024`, random) to **1.14 s** (`N = 2048`, random; **2.96 s** for `10^-25` to 1), and **0.46 s** for the `1024×1024` double-well tunneling Hamiltonian below, reaching the same `1.9e-34` / `9.6e-35` eigenvalue errors.

**Example: quantum tunnelling.** The two lowest energy levels of a particle in a double well differ by a tiny amount that FP64 cannot see. For a dense `1024×1024` Hamiltonian with $g = 0.003$ (0.37 s on the RTX 4070 Ti SUPER):

| Source | $E_1 - E_0$ |
| --- | --- |
| FP64 LAPACK | `3.49e-14` (rounding noise) |
| **`FP128` eigensolver** | **`1.508533464e-23`** |
| Theory (instanton expansion through $g^8$) | `1.508533465e-23` (relative difference `1.6e-10`) |

The extra digits are only meaningful if the matrix itself is known to more than FP64 precision, for example when its entries come from a formula, as here.

## 6. `FP128` Linear Systems (Python)

Time of a complete `crtblas.solve` call for one right-hand side, including transfers and the FP64 work of NumPy on the CPU. The matrices are random with a condition number of `1e20`, so FP64 gets no digit right. All results have an error of at most `1e-34`, for which [FLINT](https://flintlib.org) 3.6 and [mpmath](https://mpmath.org) 1.4 (with gmpy2) need 192 bits:

| `N` | RTX 4070 Ti SUPER | GTX 1080 | AMD iGPU (Ryzen 7 7800X3D) | FLINT, 16 threads | mpmath |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.009 s | 0.010 s | | **0.008 s** | 1.1 s |
| 200 | **0.022 s** | 0.023 s | 0.040 s | 0.041 s | 8.1 s |
| 500 | **0.097 s** | 0.10 s | 0.13 s | 0.28 s | |
| 1000 | **0.19 s** | 0.22 s | 0.42 s | 1.4 s | |
| 2000 | **0.49 s** | 0.69 s | | 6.8 s | |
| 4000 | **2.7 s** | 4.4 s | | | |

On Windows, version 0.3.0 was about 10 times slower than this, because numpy-quaddtype is slow there. Since version 0.3.1, the library does these steps itself. On the same computer under Windows, the RTX 4070 Ti SUPER now takes 0.019 s for `N = 100`, 0.077 s for 500, 0.16 s for 1000 and 0.41 s for 2000.

The CPU (Ryzen 7 7800X3D) does the FP64 inverses and prepares the FP128 data, so a faster GPU helps less than for products. With `N = 4000` on the RTX 4070 Ti SUPER, the products take only 0.2 s, but the FP64 inverses 1.6 s.

Each value is the best of up to five runs on Ubuntu 22.04, measured with `python3 benchmarks/bench_solve.py 1080 crtblas,flint,mpmath 100,200`. The matrix with `N = 4000` was made in a different way, and its solution is known exactly.

## 7. Linear Systems with 256 to 1024 Bits (Python)

Time of a complete `crtblas.solve_spd` call for one right-hand side, on Windows with a Ryzen 7 7800X3D. FLINT 3 (python-flint) solves the same system with the same number of bits on 16 threads:

| `N` | Bits | RTX 4070 Ti SUPER | FLINT |
| ---: | ---: | ---: | ---: |
| 1024 | 256 | **0.087 s** | 2.5 s |
| 1024 | 512 | **0.15 s** | 4.2 s |
| 1024 | 1024 | **0.43 s** | 10 s |
| 2048 | 256 | **0.27 s** | 11 s |
| 2048 | 512 | **0.48 s** | 20 s |
| 2048 | 1024 | **1.2 s** | |
| 4096 | 256 | **0.90 s** | |
| 4096 | 512 | **1.6 s** | |

- **The comparison favors `crtblas`:** python-flint offers only an LU factorization, which needs about twice as many operations as Cholesky.
- **The CPU is the limit:** with `N = 2048` and 256 bits, the GPU works for only 0.06 s, including copies.
- **Matrix:** `F @ F.T`, where `F` has `N` rows, `N + 3` columns and random whole numbers from −1024 to 1023. `crtblas` values are the best of two or three runs, FLINT values are from one run.
