# crtblas

**Cross-vendor Ozaki Scheme II `FP64` (`DGEMM`) & IEEE-754 `FP128` Quad-Precision (`QGEMM`) over Vulkan 1.3 Compute — with a real FlexiBLAS hook plugin and `LD_PRELOAD` BLAS shim.**

`crtblas` emulates high-accuracy IEEE-754 **double-precision (`FP64`)** and **quad-precision (`FP128` / `binary128`, 113-bit mantissa, ~34 decimal digits)** matrix multiplication on consumer and non-datacenter GPUs using the **Chinese Remainder Theorem (CRT)** over pairwise coprime INT8 residue channels (`16` channels for FP64, `34` channels for FP128) with exact INT32 accumulation.

- **4.36 TFLOPS of IEEE-754 `FP128` (Quad Precision) on a consumer gaming GPU:** Because no GPU has native FP128 hardware and Ozaki-II scales *linearly* with channel count (`34` vs `16`), `crtblas_qgemm` runs **6.4× faster at 128-bit quad precision than the RTX 4070 Ti SUPER's own native 64-bit FP64**, and **1,050×–2,100× faster than 16-thread CPU `__float128`** (`N = 256–512`) — even a 2-CU AMD integrated GPU beats the 16-thread Ryzen 7800X3D on the same die by **17.4×**!
- **Cross-vendor Vulkan 1.3 compute:** Pure Vulkan 1.3 shaders compiled to embedded SPIR-V. Runs on any Vulkan 1.3 GPU exposing `shaderFloat64`, `shaderInt64`, and hardware `VK_KHR_shader_integer_dot_product` (tested on **NVIDIA Ada**, **NVIDIA Pascal**, and **AMD RDNA2 / RADV**).
- **Two automatic compute paths (shared by both FP64 and FP128):**
  1. **Tensor Core fast path (`VK_NV_cooperative_matrix`, `16×16×32` `SINT8 → SINT32`):** Vectorized `uvec4` loads + fully unrolled scalar cooperative accumulators (`BM=128, BN=128, BK=64`) launching all 16 or 34 channels in a single dispatch.
  2. **Universal DP4A path (Vulkan 1.3 core `OpSDot` / `OpUDot`, `PackedVectorFormat4x8Bit`):** Runs on GPUs without Tensor Cores (e.g., Pascal GTX 1080 `IDP.4A`, AMD RDNA2 `v_dot4_i32_i8`).
- **Bit-reproducible CRT pipeline across vendors:** Pure integer bit-level scaling (FTZ-safe, no `ldexp` overflow), exact multi-limb CRT reconstruction (`7×19-bit` for FP64, `6×44-bit` for FP128), and single-step IEEE-754 round-to-nearest-even produce **0 bit differences** relative to the quantized CRT model across NVIDIA Pascal, NVIDIA Ada, AMD RDNA2, and the Python CPU reference.
- **Explicit numerical accuracy modes (`fast` / `accurate` / `strict`):** Distinguish storage format (`binary64`/`binary128`), bit-exact CRT reconstruction of scaled operands, and accuracy relative to the original mathematical product. Includes hardware per-element truncation detection (`CRTBLAS_FLAG_TRUNCATED`) and adaptive exponent-spread guards derived from the actual scaling precision $P(K)$.
- **Real FlexiBLAS 3.x Hook Plugin (`libflexiblas_hook_crtblas.so` / `libflexiblas_hook_crtblas64.so`) + `LD_PRELOAD` BLAS Shim (`libcrtblas_shim.so`):**
  - Native FlexiBLAS hook implementing `flexiblas_register`, `flexiblas_options`, `__flexiblas_hook_initialize`, `__flexiblas_hook_finalize`, and `hook_dgemm` with clean `flexiblas_chain_dgemm_` fallback chaining (verified live against upstream FlexiBLAS 3.6.0 across Fortran `dgemm_`, CBLAS `cblas_dgemm`, and hook chaining!).
  - Standalone `LD_PRELOAD` shim intercepting LP64 (`dgemm_`, `cblas_dgemm`) and ILP64 (`dgemm_64_`, `cblas_dgemm64_`), plus the `scipy_`-prefixed versions of all four used by newer NumPy and SciPy wheels, with automatic small-matrix CPU passthrough, `fork()` safety, and configurable accuracy fallback (`CRTBLAS_ACCURACY=fast|accurate|strict`).

---

## Measured Results

Tested on a Ryzen 7800X3D (16-thread) host:
- **RTX 4070 Ti SUPER in sections 1, 2, 4b and 5:** Windows 11, NVIDIA driver 621.47, commit `130fc7e`. GPU times are GPU timestamps; each value is the median of 5 runs (3 runs in 4b and 5).
- **Everything else** (GTX 1080, AMD iGPU, sections 3 and 4a, and the OpenBLAS timings in 4b): Ubuntu 22.04, NVIDIA driver 580.196.07, Mesa RADV 23.2.1, measured on an earlier version.

All GPUs verified **0 raw INT32 sum mismatches** and **0 raw output bit differences** (64-bit & 128-bit) against the Python CPU CRT oracles.

### 1. IEEE-754 `FP128` Quad-Precision `QGEMM` (34-Channel Ozaki-II vs. 16-Thread CPU `__float128`)

| GPU | Path | `N` | CPU `__float128` (16T) | GPU `FP128` | Effective `FP128` | Speedup vs. CPU | E2E (w/ PCIe) | Max Diff vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 256 | 54.67 ms (0.61 GF) | **0.052 ms** | **645 GFLOPS** | **1,051×** | 0.719 ms (76×) | `2.5e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 400.77 ms (0.67 GF) | **0.190 ms** | **1.41 TFLOPS** | **2,109×** | 1.554 ms (258×) | `5.9e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | — | **0.927 ms** | **2.32 TFLOPS** | — | 5.386 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | — | **4.586 ms** | **3.75 TFLOPS** | — | 20.794 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | — | **31.509 ms** | **4.36 TFLOPS** | — | 114.023 ms | — |
| **GTX 1080** (Pascal, 90 W) | Universal DP4A | 512 | 454.90 ms (0.59 GF) | **1.412 ms** | **190 GFLOPS** | **322×** | 7.538 ms (60×) | `5.5e-32` |
| **GTX 1080** (Pascal, 90 W) | Universal DP4A | 1024 | — | **8.401 ms** | **256 GFLOPS** | — | 34.095 ms | — |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A | 512 | 362.69 ms (0.74 GF) | **20.857 ms** | **12.9 GFLOPS** | **17.4×** | 23.125 ms (15.7×) | `5.5e-32` |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A | 1024 | — | **118.076 ms** | **18.2 GFLOPS** | — | 126.679 ms | — |

Catastrophic cancellation test (`10^16 + π - 10^16`):
- Native `FP64` relative error: **`2.73e-01`** (27% wrong — total digit loss)
- `crtblas_qgemm` (`FP128`) relative error: **`1.29e-21`** (21 decimal digits preserved after cancelling $10^{16}$)

### 2. IEEE-754 `FP64` Double-Precision `DGEMM` (16-Channel Ozaki-II vs. Vulkan Native FP64)

| GPU | Path | `N` | Native FP64 | Ozaki-II GPU | Effective FP64 | Speedup vs. Native | End-to-End (w/ PCIe) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 0.388 ms (692 GF) | **0.099 ms** | **2.71 TFLOPS** | **3.92×** | 0.712 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | 3.060 ms (702 GF) | **0.503 ms** | **4.27 TFLOPS** | **6.08×** | 2.488 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | 25.279 ms (680 GF) | **2.521 ms** | **6.81 TFLOPS** | **10.03×** | 10.298 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | 200.210 ms (686 GF) | **14.850 ms** | **9.26 TFLOPS** | **13.48×** | 44.307 ms |
| **RTX 4070 Ti SUPER** (Ada) | Universal DP4A (`NO_COOPMAT=1`) | 2048 | 25.225 ms (681 GF) | **9.117 ms** | **1.88 TFLOPS** | **2.77×** | 16.810 ms |
| **GTX 1080** (Pascal, 90 W cap) | Universal DP4A (no Tensor Cores) | 512 | 1.673 ms (160 GF) | **0.718 ms** | **374 GFLOPS** | **2.33×** | 2.972 ms |
| **GTX 1080** (Pascal, 90 W cap) | Universal DP4A (no Tensor Cores) | 1024 | 10.238 ms (210 GF) | **3.633 ms** | **591 GFLOPS** | **2.82×** | 15.116 ms |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A (`v_dot4_i32_i8`) | 1024 | 63.741 ms (33.7 GF) | **52.942 ms** | **40.6 GFLOPS** | **1.20×** | 56.237 ms |

### 3. Zero-Code-Change NumPy (`LD_PRELOAD`) at `4096 × 4096`

| Configuration | Wall Time | Effective Throughput |
| --- | ---: | ---: |
| Stock NumPy (Ryzen 7800X3D, AVX-512 OpenBLAS) | 303.32 ms | 453 GFLOPS |
| Stock NumPy + `LD_PRELOAD=build/libcrtblas_shim.so` (RTX 4070 Ti SUPER) | **78.11 ms** | **1.76 TFLOPS** (**3.88×** speedup E2E) |

### 4. Real-World Scientific Workload: Quantum Chemistry (`PySCF`)

Reproducible scripts: [`benchmarks/bench_pyscf_qc.py`](benchmarks/bench_pyscf_qc.py) (end-to-end unmodified PySCF via `LD_PRELOAD`) and [`benchmarks/bench_pyscf_gpu_vs_gpu.py`](benchmarks/bench_pyscf_gpu_vs_gpu.py) (GPU-resident real PySCF DF-MP2 contractions `L_i^T @ L_j` vs. **NVIDIA cuBLAS 12.9** `cublasDgemm_v2` and Vulkan Native FP64; it does not load cuBLAS 13, so the RTX 4070 table in 4b was measured with a separate C++ harness on the same tensors).

#### 4a. Unmodified PySCF End-to-End (`LD_PRELOAD`, zero code changes) vs. 16-Thread AVX-512 OpenBLAS

Run with `CRTBLAS_DEVICE=4070 CRTBLAS_ACCURACY=fast` (Ryzen 7800X3D 16-thread OpenBLAS baseline; chemical accuracy = $1.6 \times 10^{-3}\text{ Ha} = 1.0\text{ kcal/mol}$):

| Molecule / Basis | Atoms / AOs | Offloaded | CPU DF-MP2 | `crtblas` 4070 DF-MP2 | **DF-MP2 Speedup** | Full Pipeline (RHF+MP2) | $\|\Delta E\|$ (Ha) | $\|\Delta E\|$ (kcal/mol) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naphthalene** ($\text{C}_{10}\text{H}_8$) / `cc-pVQZ` | 18 / 790 | 1.40 TF | 4.25 s | **2.81 s** | **1.51×** | 25.44 s → 26.68 s (0.95×) | `1.48e-12` | `9.27e-10` |
| **Anthracene** ($\text{C}_{14}\text{H}_{10}$) / `cc-pVQZ` | 24 / 1,070 | 5.42 TF | 15.83 s | **7.78 s** | **2.03×** | 70.72 s → **58.52 s** (**1.21×**) | `7.96e-13` | `4.99e-10` |
| **Coronene** ($\text{C}_{24}\text{H}_{12}$) / `def2-TZVP` | 36 / 816 | 6.33 TF | 19.36 s | **9.15 s** | **2.12×** | 66.65 s → **50.88 s** (**1.31×**) | `2.27e-13` | `1.43e-10` |
| **Ovalene** ($\text{C}_{32}\text{H}_{14}$) / `def2-TZVP` | 46 / 1,076 | **23.95 TF** | 70.93 s | **28.05 s** | **2.53×** | 228.49 s → **167.21 s** (**1.37×**) | `2.05e-12` | `1.28e-09` |

Additional unmodified PySCF runs:
- **Gold-standard `CCSD(T)` (`Naphthalene / cc-pVDZ`, 7.29 TFLOPs offloaded):** CCSD `83.64 s → 74.07 s` (**1.13×**), $|\Delta E_{\text{CCSD}}| = 1.0 \times 10^{-12}\text{ Ha}$, $|\Delta E_{\text{(T)}}| = 0.0\text{ Ha}$ (12 digits exact).
- **GTX 1080 (90 W) on `Coronene / def2-TZVP` (6.33 TFLOPs offloaded):** DF-MP2 `25.88 s` vs. `19.34 s` on 16-thread Zen 4 AVX-512 (`0.75×`, $|\Delta E| = 2.84 \times 10^{-12}\text{ Ha}$).

#### 4b. Direct GPU-vs-GPU: `crtblas` Ozaki-II vs. NVIDIA cuBLAS & Vulkan Native FP64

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
| **GTX 1080** (Pascal, 90 W, `DP4A`) | | | | | | | |
| Naphthalene / `cc-pVQZ` | `756×756×1468` (300) | 242 GF (`6.94 ms`) | 193 GF (`8.68 ms`) | **534 GF (`3.14 ms`)** | **2.21×** | **1.03×** | `5.23e-16` → **`4.61e-16`** |
| Anthracene / `cc-pVQZ` | `1023×1023×1994` (561) | 214 GF (`19.53 ms`) | 202 GF (`20.66 ms`) | **390 GF (`10.71 ms`)** | **1.82×** | 0.79× | `1.34e-15` → **`4.82e-16`** |
| Ovalene / `def2-TZVP` | `971×971×2652` (2,556) | 195 GF (`25.68 ms`) | 198 GF (`25.30 ms`) | **291 GF (`17.18 ms`)** | **1.50×** | 0.54× | `1.64e-15` → **`5.39e-16`** |
| **AMD Radeon iGPU** (RADV, 2 CU, `DP4A`) | | | | | | | |
| Anthracene / `cc-pVQZ` | `1023×1023×1994` (561) | — | 33.6 GF (`124.2 ms`) | **49.9 GF (`83.6 ms`)** | — | 0.10× (`1.49×` vs Vk) | `1.34e-15` → **`4.82e-16`** |

On **Ovalene** (12.78 TFLOPs of DF-MP2 contractions) on the RTX 4070 Ti SUPER, projected GPU-resident compute time drops from **22.40 s** (cuBLAS 13.11 native FP64) / **23.52 s** (16-thread AVX-512 CPU) to **2.34 s** (**9.56× faster than cuBLAS native**; cuBLAS's 55-bit emulation projects to 2.73 s), with **4× lower Frobenius error than native FP64** (`1.83e-16` vs. `7.63e-16`) because Ozaki-II accumulates all $K=2652$ products with exact integer arithmetic before a single final IEEE-754 rounding.

> **Practical accuracy note for Quantum Chemistry:** Symmetry-forbidden and long-range orbital elements in real quantum chemistry tensors are typically numerical noise at $10^{-18}\text{–}10^{-29}$ alongside $O(1)$ amplitudes (`spread = 62–95`). In `CRTBLAS_ACCURACY=accurate`, the adaptive exponent-spread guard detects those tiny entries and falls back (`1,644 / 1,644` calls on `naphthalene_qz`). Because PySCF itself screens integrals at $10^{-12}$ and physical amplitudes are well-conditioned, `CRTBLAS_ACCURACY=fast` (which retains NaN/Inf guards while letting sub-$2^{-56}$ noise quantize to zero) reproduces all DF-RHF, DF-MP2, CCSD, and CCSD(T) energies to **$2 \times 10^{-13}\text{–}2 \times 10^{-12}\text{ Ha}$** (~$10^9\times$ tighter than chemical accuracy).

### 5. `FP128` Symmetric Eigensolver (Example)

[`examples/fp128_eigen.hpp`](examples/fp128_eigen.hpp) computes all eigenvalues and eigenvectors of a dense symmetric `FP128` matrix. LAPACK computes an ordinary FP64 eigendecomposition on the CPU, then a few refinement steps, each made of four `crtblas_qgemm` products, bring it to `FP128` accuracy (method: Ogita & Aishima). It needs LAPACK; the `crtblas` library itself does not.

RTX 4070 Ti SUPER, matrices with known eigenvalues of magnitude up to 1:

| Eigenvalues | `N` | Total | FP64 LAPACK (CPU) | `crtblas_qgemm` (w/ PCIe) | Other CPU work | Max Eigenvalue Error: FP64 → **`FP128`** |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Random in `[-1, 1]` | 1024 | **0.28 s** | 0.18 s | 0.04 s | 0.06 s | `4.4e-16` → **`1.9e-34`** |
| Random in `[-1, 1]` | 2048 | **0.93 s** | 0.51 s | 0.20 s | 0.22 s | `1.1e-15` → **`1.9e-34`** |
| Random in `[-1, 1]` | 4096 | **3.97 s** | 2.23 s | 0.87 s | 0.88 s | `8.9e-16` → **`2.9e-34`** |
| `10^-25` to 1, log-spaced | 1024 | **0.49 s** | 0.23 s | 0.10 s | 0.16 s | `5.8e-16` → **`1.9e-34`** |
| `10^-25` to 1, log-spaced | 2048 | **1.90 s** | 0.71 s | 0.56 s | 0.64 s | `5.1e-16` → **`9.6e-35`** |
| `10^-25` to 1, log-spaced | 4096 | **7.47 s** | 2.79 s | 2.09 s | 2.59 s | `4.4e-16` → **`1.9e-34`** |

**Example: quantum tunnelling.** The two lowest energy levels of a particle in a double well differ by a tiny amount that FP64 cannot see. For a dense `1024×1024` Hamiltonian with $g = 0.003$ (0.37 s on the RTX 4070 Ti SUPER):

| Source | $E_1 - E_0$ |
| --- | --- |
| FP64 LAPACK | `3.49e-14` (rounding noise) |
| **`FP128` eigensolver** | **`1.508533464e-23`** |
| Theory (instanton expansion through $g^8$) | `1.508533465e-23` (relative difference `1.6e-10`) |

The extra digits are only meaningful if the matrix itself is known to more than FP64 precision, for example when its entries come from a formula, as here.

### Accuracy & Numerical Contract

It is important to distinguish four separate layers of correctness in Ozaki Scheme II:
1. **Storage format:** Inputs and outputs are standard IEEE-754 `binary64` (8 B) or `binary128` (16 B).
2. **Quantized CRT exactness:** Given the row/column-scaled integer operands, INT32 accumulation, CRT reconstruction, and single-step RNE are **bit-exact** (0 raw bit differences across RTX 4070, GTX 1080, AMD RADV, and CPU CRT oracle).
3. **Input-splitting precision budget:** Each row of $A$ and column of $B$ shares a single exponent scale and is truncated to $P(K)$ bits (`P <= 56` for FP64, `P <= 120` for FP128; `P` decreases as $K$ grows to keep $K \cdot 2^{2P} < M/4$). This leaves at most **3 guard bits** for FP64 ($56 - 53$) and **7 guard bits** for FP128 ($120 - 113$) at $K \le 2048$. Entries smaller than $2^{-(P - W)}$ relative to their row/column max lose trailing bits during splitting — which can lose accuracy under wide intra-row spread, anti-aligned magnitudes, or severe cancellation (e.g., `A = [1, 2^-30 + 2^-56], B = [-2^-30, 1]` in FP64 or `A = [1, 2^-8 + 2^-120], B = [-2^-8, 1]` in FP128).
4. **Explicit accuracy modes (`crtblas_set_accuracy` / `CRTBLAS_ACCURACY`):**

| Mode | Guard | Mathematical Contract |
| --- | --- | --- |
| **`strict`** | Exact per-element dropped-bit check (`CRTBLAS_FLAG_TRUNCATED`) | Zero input-bit truncation allowed. When `CRTBLAS_OK` is returned, the result is the **exact correctly-rounded mathematical product** ($\le 0.5$ ULP of the infinite-precision dot product, immune to cancellation). Falls back whenever any non-zero input bit would be truncated. |
| **`accurate`** *(shim default)* | Adaptive spread guard derived from $P(K)$: `P(K) - 40` (FP64, `16` at $K \le 2048$) / `P(K) - 88` (FP128, `32` at $K \le 2048$) | Protects against extreme anti-aligned scaling while accelerating well-scaled dense matrices; shrinks automatically as $K$ increases. |
| **`fast`** *(raw C-API default)* | NaN/Inf & hardware/K limits only | Standard Ozaki-II normwise-accurate mode ($|C_{ij} - (AB)_{ij}| \lesssim K \cdot 2^{-P(K)} \|A_i\|_\infty \|B_j\|_\infty$). Still sets `CRTBLAS_FLAG_TRUNCATED` in `timing.flags` for caller diagnostics. |

Independent exact-rational validation (`python3 tests/accuracy_report.py 1080`, comparing GPU output against `fractions.Fraction` dot products of the **original unquantized inputs**):

| Input Regime (`FP64`, `K <= 32`) | Recon Diff | Max ULP | Max Rel Err | Comp. Backward Err | Normwise Err | Cancel Fail | Trunc Flag | `accurate` / `strict` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Uniform `[0.5, 4]` (spread $\le 3$) | 0 | `0.5` | `1.05e-16` | `3.44e-17` | `4.30e-16` | 0 | no | GPU / GPU |
| Wide row/col scales ($2^{\pm 20}$), tight rows | 0 | `0.5` | `1.05e-16` | `3.44e-17` | `4.30e-16` | 0 | no | GPU / GPU |
| Gaussian $\mathcal{N}(0, 1)$ (spread 12) | 0 | `24` | `2.90e-15` | `5.32e-17` | `2.36e-16` | 0 | YES | GPU / Fallback |
| Near-cancel `A=[1, 2^-3+2^-55]` (spread 3) | 0 | `0` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | no | GPU / GPU |
| Near-cancel cliff `A=[1, 2^-4+2^-56]` (spread 4) | 0 | `4.5e+15` | `1.00e+00` | `1.11e-16` | `1.39e-17` | 1 | YES | GPU / Fallback |
| Adversarial cancel `A=[1, 2^-30+2^-56]` (spread 30) | 0 | `4.5e+15` | `1.00e+00` | `7.45e-09` | `1.39e-17` | 1 | YES | Fallback / Fallback |
| Adversarial anti-align `B=[2^-30, 1]` (spread 30) | 0 | `3.4e+07` | `7.45e-09` | `7.45e-09` | `1.39e-17` | 0 | YES | Fallback / Fallback |

*(Future roadmap: adaptive residue counts and multi-pass/outlier splitting for workloads that require GPU execution beyond the single-pass precision budget.)*

---

## Build

Requires a Vulkan 1.3 driver, Vulkan headers (`libvulkan-dev`), `glslangValidator` (`glslang-tools`), `g++` (with `libquadmath` for `test_qgemm`), and `python3`.

```bash
make -j
```

Build outputs in `build/`:
- `build/libcrtblas.so` — Core C-API Vulkan Ozaki-II library (`crtblas_dgemm` + `crtblas_qgemm`, SPIR-V shaders embedded).
- `build/libflexiblas_hook_crtblas.so` / `build/libflexiblas_hook_crtblas64.so` — Official FlexiBLAS 3.x hook plugins (LP64 & ILP64, zero build-time FlexiBLAS header dependency).
- `build/libcrtblas_shim.so` — Drop-in `LD_PRELOAD` BLAS interceptor (LP64 & ILP64).
- `build/test_crtblas` — Device lister, FP64 verifier, and multi-GPU FP64 benchmark CLI.
- `build/test_edge_cases` — Adversarial FP64 edge-case suite (partial tiles, strides/canaries, subnormals, limit guards, accuracy modes).
- `build/test_qgemm` — FP128 (`binary128`) edge-case verifier and GPU vs. multi-threaded CPU `__float128` benchmark CLI.
- `build/fp128_eigen` — `FP128` symmetric eigensolver example. Not built by default: run `make build/fp128_eigen` (needs LAPACK, e.g. `liblapack-dev`, or set `LAPACK_LIBS`).

---

## Usage

### 1. Python: `FP128` Matrix Products and Eigenvalues

```bash
sudo apt install build-essential glslang-tools libvulkan-dev   # needed to compile the library
uv add "crtblas @ git+https://github.com/rudygt/crtblas"
# or: pip install "git+https://github.com/rudygt/crtblas"
```

```python
with crtblas.Device() as gpu:
    c = gpu.matmul(a, b)     # FP128 or FP64 NumPy arrays
    w, v = gpu.eigh(a)       # all eigenvalues and eigenvectors in FP128
```

From a checkout, `uv run examples/quickstart.py` builds everything and runs a first example; `uv run examples/tunnel.py` is the tunnelling example above. See the [Python API](docs/python.md) for installation, `FP128` arrays and limits. Linux x86-64, Python 3.12+.

### 2. C/C++ API for IEEE-754 `FP128` (`QGEMM`)

`crtblas_f128_t` is a 16-byte struct `{ uint64_t lo, hi; }` bit-identical in memory to GCC/Clang `__float128` / `_Float128` and Fortran `REAL(16)` on little-endian systems:

```c
#include "crtblas.h"

crtblas_ctx_t *ctx = crtblas_create(NULL); /* or "4070", "1080", "radv" */
crtblas_f128_t one  = {0, 0x3FFF000000000000ULL};
crtblas_f128_t zero = {0, 0};
crtblas_qgemm(ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
              M, N, K, one, A, K, B, N, zero, C, N, NULL);
crtblas_destroy(ctx);
```

### 3. FlexiBLAS Hook Plugin (`FLEXIBLAS_HOOK=CRTBLAS`)

Install `build/libflexiblas_hook_crtblas.so` and `build/libcrtblas.so` into your FlexiBLAS hook directory (e.g. `/usr/lib64/flexiblas/` or `$(flexiblas-config --libdir)/flexiblas/`), then enable with an environment variable or `~/.flexiblasrc`:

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

### 4. Drop-in NumPy / SciPy / PySCF FP64 Acceleration (`LD_PRELOAD`)

```bash
LD_PRELOAD=$PWD/build/libcrtblas_shim.so \
  CRTBLAS_DEVICE=4070 \
  CRTBLAS_VERBOSE=1 \
  python3 tests/test_numpy_shim.py
```

Environment variables:
- `CRTBLAS_DEVICE` — Device index (`0`, `1`, `2`) or case-insensitive substring (`4070`, `1080`, `radv`). Auto-selects the first discrete DP4A GPU if unset.
- `CRTBLAS_MIN_OPS` — Minimum $M \cdot N \cdot K$ to offload to GPU (default: `134217728` $\approx 512^3$). Smaller calls pass through to CPU BLAS.
- `CRTBLAS_MIN_AI` — Minimum arithmetic intensity $\frac{2MNK}{8(MK + KN + MN)}$ in FLOPs/byte to offload over PCIe (default: `32`). Keeps skinny PCIe-bound contractions on CPU cache.
- `CRTBLAS_ACCURACY` — `strict` (zero input-bit truncation; exact $\le 0.5$ ULP product or CPU fallback), `accurate` *(default; adaptive spread guard derived from $P(K)$)*, or `fast` (NaN/Inf guard only; standard Ozaki-II normwise accuracy).
- `CRTBLAS_MAX_SPREAD` — Optional explicit override for max allowed intra-row/col exponent spread (`0` disables the spread check while preserving NaN/Inf and `strict` truncation checks).
- `CRTBLAS_NO_COOPMAT=1` — Force the universal DP4A shader even on Tensor Core GPUs.
- `CRTBLAS_ALLOW_SOFT_DP4A=1` — Testing only: accept devices without hardware-accelerated DP4A, such as `llvmpipe`.
- `CRTBLAS_VERBOSE=1` — Log per-call timings and exit summary to `stderr`, or a notice if the program loaded a BLAS library but no `DGEMM` call was intercepted.
- `CRTBLAS_DISABLE=1` — Bypass GPU offload completely.

Tested with NumPy 1.19 to 2.5 and SciPy 1.5 to 1.18. NumPy computes `A @ A.T` and `A.T @ A` with `DSYRK` instead of `DGEMM`, so those products stay on the CPU. The names without a `64_` suffix are assumed to take 32-bit integers, so a BLAS that uses them with 64-bit integers (such as MKL's ILP64 interface) is not supported.

### 5. Verify & Benchmark Across GPUs

`make check` runs the edge-case, bit-exactness, accuracy, shim, fork-safety, eigensolver and Python package tests. It needs NumPy but no GPU (the eigensolver test also needs LAPACK and the Python package test needs `uv` or `numpy-quaddtype`; each is skipped without it): by default it uses Mesa's CPU Vulkan driver (`llvmpipe`, from `mesa-vulkan-drivers`), which covers the DP4A path but not cooperative matrices.

```bash
make -j check                      # CPU Vulkan driver
make -j check CHECK_DEVICE=4070    # real GPU, including the Tensor Core path
make check-flexiblas FLEXIBLAS_LIBDIR=/usr/lib64   # live hook test; needs FlexiBLAS 3.x
```

Per-device verification and benchmarks:

```bash
./build/test_crtblas --list
python3 tests/verify_all_gpus.py 4070 1080 radv
python3 tests/verify_f128_all_gpus.py 4070 1080 radv
./build/test_edge_cases 4070
./build/test_qgemm --bench 4070 7 128 256 512 1024 2048 4096
./build/test_crtblas --bench 4070 7 128 512 1024 2048 4096
./build/fp128_eigen --device 4070 tunnel      # double-well example
./build/fp128_eigen --device 4070 bench 1024 2048 4096
# Quantum Chemistry (requires PySCF; optional nvidia-cublas-cu12 for cuBLAS comparison):
python3 benchmarks/bench_pyscf_qc.py --compare naphthalene_qz anthracene_qz coronene_tz ovalene_tz --device 4070 --accuracy fast
python3 benchmarks/bench_pyscf_gpu_vs_gpu.py --devices 4070 1080 radv
```

---

## Algorithm & References

- **FP64 (16 channels):** 16 pairwise coprime moduli $\le 256$ (`256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191`, $M > 2^{125.19}$), 2× `OpUDot` per element for 56-bit splitting, `7×19-bit` signed limb CRT reconstruction.
- **FP128 (34 channels):** 34 pairwise coprime moduli $\le 256$ (`256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103`, $M \approx 2^{254.95} < 2^{255}$), 4× `OpUDot` per element for 120-bit (15-byte) splitting, `6×44-bit` signed `int64` limb CRT reconstruction into 256-bit unsigned magnitude, and single-step exact IEEE-754 `binary128` RNE.
- Both precisions share the exact same `gemm_coopmat.comp` / `gemm_dp4a.comp` INT8 matrix multiplication kernels (`Z = 16` or `Z = 34`).

### References
- K. Ozaki, Y. Uchino, and T. Imamura, *"Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique"*, [arXiv:2504.08009](https://arxiv.org/abs/2504.08009).
- P. Mazumder, A. Calotoiu, and T. Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, arXiv:2609.37693.
- T. Ogita and K. Aishima, *"Iterative refinement for symmetric eigenvalue decomposition"*, Japan J. Indust. Appl. Math. 35 (2018), [doi:10.1007/s13160-018-0310-3](https://doi.org/10.1007/s13160-018-0310-3), and *"II: clustered eigenvalues"*, 36 (2019), [doi:10.1007/s13160-019-00348-4](https://doi.org/10.1007/s13160-019-00348-4).
- J. Zinn-Justin and U. D. Jentschura, *"Multi-instantons and exact results II"*, [arXiv:quant-ph/0501137](https://arxiv.org/abs/quant-ph/0501137) (tunnel splitting, eq. 8.13a).

## License

Apache-2.0 — see [LICENSE](LICENSE).
