# crtblas Roadmap

This document outlines the potential engineering, numerical, performance, and ecosystem tracks for **`crtblas`** following the `v0.3` milestone on `main`.

---

## Current Baseline (`v0.3` on `main`)

Already built, verified across **NVIDIA Ada (RTX 4070 Ti SUPER)**, **NVIDIA Pascal (GTX 1080, 90 W)**, and **AMD RDNA2 (RADV 2-CU iGPU)**, and pushed to `main`:

- **FP64 (`crtblas_dgemm`):** 16-channel Ozaki-II over Vulkan 1.3 (`VK_NV_cooperative_matrix` Tensor Core + universal `OpSDot`/`OpUDot` DP4A), up to **8.51 TFLOPS** (`12.3×` native FP64 on RTX 4070 Ti SUPER) and **591 GFLOPS** (`2.82×` native FP64 on GTX 1080).
- **FP128 (`crtblas_qgemm`):** 34-channel IEEE-754 `binary128` quad precision (~34 decimal digits), up to **3.65 TFLOPS** on RTX 4070 Ti SUPER (**5.3× faster than its own native FP64**, **1,769×** faster than 16-thread CPU `__float128`) and **17.4×** faster than 16-thread CPU even on a 2-CU AMD iGPU.
- **Bit-exact cross-vendor CRT pipeline:** 0 raw bit differences across NVIDIA Ada, NVIDIA Pascal, AMD RADV, and CPU Python CRT oracles; pure integer subnormal normalization and single-step RNE.
- **Explicit accuracy modes (`fast` / `accurate` / `strict`):** Exact hardware per-element dropped-bit flag (`CRTBLAS_FLAG_TRUNCATED`), adaptive spread guard derived from $P(K)$, adversarial cancellation tests, and independent exact-rational verification (`tests/accuracy_report.py`).
- **Drop-in ecosystem hooks:** Official **FlexiBLAS 3.x** LP64 & ILP64 hook plugins (`libflexiblas_hook_crtblas*.so`) and **`LD_PRELOAD` BLAS shim** (`libcrtblas_shim.so`) with `CRTBLAS_MIN_AI` roofline guard, `fork()` safety, and automatic fallback.
- **Real-world Quantum Chemistry evidence (`PySCF`):**
  - Unmodified CPU PySCF via `LD_PRELOAD`: up to **2.53× E2E DF-MP2 speedup** (`Ovalene / def2-TZVP`, 23.95 TFLOPs offloaded, $|\Delta E| = 2.05 \times 10^{-12}\text{ Ha}$).
  - Direct GPU-vs-GPU on real PySCF DF-MP2 integral contractions ($L_i^T L_j$): **7.08×–8.53× faster than NVIDIA `cuBLAS 12.9` FP64** on RTX 4070 Ti SUPER (**1.50×–2.21× faster than cuBLAS 12.9** on GTX 1080), with **lower relative Frobenius error** than cuBLAS 12 (`4.6–5.4e-16` vs. `8.0e-16–1.4e-15`).

---

## Track 1: Real-World `FP128` (`QGEMM`) Scientific Evidence *(High Impact, Unique Niche)*

No consumer or datacenter GPU has native FP128 hardware, making `crtblas_qgemm` uniquely compelling for high-precision scientific computing.

- [ ] **Blocked GPU FP128 Cholesky / LU / Iterative Refinement Solver (`benchmarks/bench_fp128_solver.cpp`):**
  - Implement a blocked right-looking dense Cholesky (`QPOTRF`) and LU (`QGETRF`) solver where panel factorization runs on CPU (`__float128`) and the $O(N^3)$ trailing-matrix Schur complement update calls `crtblas_qgemm`.
  - Benchmark on genuinely ill-conditioned systems ($\kappa = 10^{18}\text{–}10^{25}$) where **native FP64 completely fails (0 correct digits)**:
    - Hilbert / Vandermonde / dense RBF interpolation matrices.
    - Spectral collocation operators.
    - Quantum chemistry near-linear-dependent diffuse basis overlap orthogonalization ($S^{-1/2}$ in `aug-cc-pV5Z` / Rydberg bases).
  - Measure end-to-end solver wall time vs. 16-thread CPU `__float128` / `MPLAPACK` / `mpmath`, plus exact backward error $\|Ax - b\|_\infty / (\|A\|_\infty \|x\|_\infty)$ (~30+ digits).
- [ ] **Mixed-Precision FP64/FP128 Iterative Refinement (`QIR`):**
  - Fast FP64 factorization + `crtblas_qgemm` FP128 residual & refinement steps to recover full 34-digit solutions on moderately ill-conditioned systems ($\kappa = 10^8\text{–}10^{14}$).

---

## Track 2: GPU-Resident API & PCIe Bottleneck Elimination *(Biggest Real-World Speedup Multiplier)*

In `PySCF` `LD_PRELOAD` profiling, **65%–75% of wall time** on `750×750×2000` contractions was spent in host `memcpy` + PCIe staging transfer (effective ~8 GB/s vs. 26 GB/s PCIe Gen4 hardware), while GPU compute itself ran at 3.6–4.8 TFLOPS.

- [ ] **Persistent GPU-Resident Buffer API (`crtblas_buf_t`):**
  - Expose `crtblas_alloc`, `crtblas_upload`, `crtblas_download`, `crtblas_free`, `crtblas_dgemm_device`, and `crtblas_qgemm_device` in `include/crtblas.h`.
  - Enables GPU-native solvers and a lightweight **PySCF GPU-resident DF-MP2 / DF-CCSD plugin** that keeps the 3-center integrals $L^P_{ia}$ in VRAM and unlocks the full **7×–8.5× speedup over cuBLAS 12** end-to-end.
- [ ] **Eliminate Double-Copy Host Upload (`src/crtblas.cpp`):**
  - Benchmark direct upload into Resizable BAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) when available, or `HOST_CACHED` + multi-threaded/SIMD packing + async transfer queue / double-buffered DMA-compute overlap.
  - Target lifting host-to-GPU effective transfer from ~8 GB/s toward 20+ GB/s (nearly doubling `LD_PRELOAD` speedups across medium $N=512\text{–}2048$ shapes).
- [ ] **Batched / Strided GEMM (`crtblas_dgemm_batched`, `crtblas_qgemm_batched`):**
  - Single command-buffer submission for batches of contractions (eliminating per-call fence sync and GPU idle clock downclocking seen during sparse SCF bursts).
- [ ] **Expand BLAS-3 Coverage in Shim & FlexiBLAS Hook:**
  - Add **`DSYRK`**, **`DTRSM`**, and **`DSYMM`** (with automatic routing to `crtblas_dgemm` where profitable) so blocked LAPACK routines (`dpotrf`, `dgetrf`, `dsyevd`, `dgesdd`) stay accelerated end-to-end.

---

## Track 3: Cross-Vendor Matrix Cores & Multi-Platform Porting *(Windows, macOS, AMD RDNA3/4, Intel Arc)*

- [ ] **Migrate from `VK_NV_cooperative_matrix` to `VK_KHR_cooperative_matrix`:**
  - One standard Khronos SPIR-V shader path unlocking hardware INT8 matrix engines across **NVIDIA Turing/Ampere/Ada/Blackwell**, **AMD RDNA3/RDNA4 (WMMA)**, **Intel Arc (XMX)**, and **Qualcomm/ARM mobile GPUs**.
- [ ] **Windows Build & Packaging (`CMakeLists.txt`):**
  - Clean cross-platform CMake build (MSVC / MinGW / Clang + LunarG Vulkan SDK + `glslangValidator`), DLL export macros (`CRTBLAS_API`), and Windows FlexiBLAS / OpenBLAS integration.
- [ ] **Apple Silicon Port (M1/M2/M3/M4 — Metal or MoltenVK):**
  - Unified memory eliminates the PCIe transfer bottleneck completely!
  - Prototype a Metal compute backend (or MoltenVK DP4A path) targeting Apple Silicon's `simdgroup` / INT8 throughput for zero-copy FP64 & FP128 matrix multiplication on laptops.
- [ ] **Python Package (`pycrtblas`):**
  - Lightweight `ctypes`/nanobind package (`pip install crtblas`) exposing `crtblas.dgemm`, `crtblas.qgemm`, `crtblas.DeviceMatrix`, and optional drop-in `PySCF` / `SciPy` hooks.

---

## Track 4: Numerical Precision & Dynamic-Range Hardening

Directly addresses the remaining limitations identified during our numerical precision review and PySCF tensor profiling:

- [ ] **Multi-Pass / Adaptive-Channel Ozaki-II Splitting:**
  - For matrices whose intra-row exponent spread exceeds single-pass $P(K)$ guard bits (e.g., `spread=30` cancellation or extreme ill-conditioning), add a 2-pass / outlier-split GPU path (or adaptive 20–24 channel FP64 mode) instead of falling back to CPU.
- [ ] **Documented Noise-Floor Option for Physical Tensors:**
  - In quantum chemistry (`PySCF`), symmetry-forbidden entries sit at $10^{-18}\text{–}10^{-29}$ beside $O(1)$ entries (`spread = 62–95`), triggering `accurate` mode fallback even though those entries are below PySCF's $10^{-12}$ Schwarz screening threshold.
  - Explore an explicit, opt-in relative floor mode (distinct from `strict` and `accurate`) with clear backward-error guarantees and adversarial test coverage.
- [ ] **Continuous Numerical CI:**
  - Automated GitHub Actions / self-hosted runner checks for `test_edge_cases`, `accuracy_report.py` (exact rational oracle), `verify_all_gpus.py`, `verify_f128_all_gpus.py`, and `test_flexiblas_hook`.

---

## Track 5: Additional Real-World Workloads & Community Contributions

- [ ] **Dense Gaussian Processes / Kernel Ridge Regression (`SciPy` / `FlexiBLAS`):**
  - Real RBF/Matérn dense covariance Cholesky & solves at $N = 2048\text{–}8192$ via `FLEXIBLAS_HOOK=CRTBLAS` (measuring residual accuracy, fallback rate, and wall time vs. CPU OpenBLAS).
- [ ] **Upstream FlexiBLAS 3.6.0 Bug Report / PR:**
  - Report and submit a fix for the upstream bug we discovered in FlexiBLAS 3.6.0 `src/wrapper_cblas.c` (`LOAD_CHOOK(hooks, hook_handle, dgemm, cblas_dgemm)` overwriting `hooks->dgemm` instead of `hooks->cblas_dgemm`).
- [ ] **Technical Write-Up / Release (`v0.4` / `v1.0`):**
  - Consolidate the FP64 + FP128 + PySCF (vs. AVX-512 OpenBLAS & NVIDIA cuBLAS 12.9) evidence into a clear technical blog post / benchmark report and tag a formal GitHub release with prebuilt Linux & Windows binaries.

---

## Suggested Execution Order

1. **Quickest unique win:** Track 1 (**Blocked FP128 Cholesky/LU solver** on $\kappa = 10^{20}$ ill-conditioned matrices) — pairs our 3.65 TFLOPS quad-precision engine with a real solver where FP64 fails completely.
2. **Highest engineering leverage:** Track 3 (**CMake + Windows build** + **`VK_KHR_cooperative_matrix`**) & Track 2 (**GPU-resident API + zero-double-copy upload**).
3. **Deepest numerical differentiation:** Track 4 (**2-pass / adaptive Ozaki-II**) so even high-spread matrices stay on GPU with strict accuracy guarantees.
