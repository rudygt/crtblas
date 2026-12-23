# crtblas

**Cross-vendor Ozaki Scheme II `FP64` (`DGEMM`) & IEEE-754 `FP128` Quad-Precision (`QGEMM`) over Vulkan 1.3 Compute — with a drop-in `LD_PRELOAD` BLAS shim.**

`crtblas` emulates high-accuracy IEEE-754 **double-precision (`FP64`)** and **quad-precision (`FP128` / `binary128`, 113-bit mantissa, ~34 decimal digits)** matrix multiplication on consumer and non-datacenter GPUs using the **Chinese Remainder Theorem (CRT)** over pairwise coprime INT8 residue channels (`16` channels for FP64, `34` channels for FP128) with exact INT32 accumulation.

- **3.65 TFLOPS of IEEE-754 `FP128` (Quad Precision) on a consumer gaming GPU:** Because no GPU has native FP128 hardware and Ozaki-II scales *linearly* with channel count (`34` vs `16`), `crtblas_qgemm` runs **5.3× faster at 128-bit quad precision than the RTX 4070 Ti SUPER's own native 64-bit FP64**, and **1,700×–5,000× faster than 16-thread CPU `__float128`** — even a 2-CU AMD integrated GPU beats the 16-thread Ryzen 7800X3D on the same die by **17.4×**!
- **Cross-vendor Vulkan 1.3 compute:** Pure Vulkan 1.3 shaders compiled to embedded SPIR-V. Runs on any Vulkan 1.3 GPU exposing `shaderFloat64`, `shaderInt64`, and hardware `VK_KHR_shader_integer_dot_product` (tested on **NVIDIA Ada**, **NVIDIA Pascal**, and **AMD RDNA2 / RADV**).
- **Two automatic compute paths (shared by both FP64 and FP128):**
  1. **Tensor Core fast path (`VK_NV_cooperative_matrix`, `16×16×32` `SINT8 → SINT32`):** Vectorized `uvec4` loads + fully unrolled scalar cooperative accumulators (`BM=128, BN=128, BK=64`) launching all 16 or 34 channels in a single dispatch.
  2. **Universal DP4A path (Vulkan 1.3 core `OpSDot` / `OpUDot`, `PackedVectorFormat4x8Bit`):** Runs on GPUs without Tensor Cores (e.g., Pascal GTX 1080 `IDP.4A`, AMD RDNA2 `v_dot4_i32_i8`).
- **Bit-reproducible across vendors:** Pure integer bit-level scaling (FTZ-safe, no `ldexp` overflow), exact multi-limb CRT reconstruction (`7×19-bit` for FP64, `6×44-bit` for FP128), single-step IEEE-754 round-to-nearest-even (including subnormals down to $2^{-16494}$), and `precise` `alpha/beta` scaling produce **0 bit differences** across NVIDIA Pascal, NVIDIA Ada, AMD RDNA2, and the Python CPU reference.
- **Drop-in `LD_PRELOAD` BLAS shim (`libcrtblas_shim.so`):** Intercepts both LP64 (`dgemm_`, `cblas_dgemm`) and ILP64 (`dgemm_64_`, `cblas_dgemm64_` for NumPy's `openblas64_`) with automatic small-matrix CPU passthrough, `fork()` safety, and a **dynamic-range safety guard**.

---

## Measured Results

Tested on Ubuntu 22.04 (NVIDIA driver 580.196.07, Mesa RADV 23.2.1, Ryzen 7800X3D 16-thread host). All GPUs verified **0 raw INT32 sum mismatches** and **0 raw output bit differences** (64-bit & 128-bit) against the Python CPU CRT oracles.

### 1. IEEE-754 `FP128` Quad-Precision `QGEMM` (34-Channel Ozaki-II vs. 16-Thread CPU `__float128`)

| GPU | Path | `N` | CPU `__float128` (16T) | GPU `FP128` | Effective `FP128` | Speedup vs. CPU | E2E (w/ PCIe) | Max Diff vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 256 | 71.42 ms (0.47 GF) | **0.067 ms** | **503 GFLOPS** | **1,072×** | 1.087 ms (66×) | `2.5e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 402.01 ms (0.67 GF) | **0.227 ms** | **1.18 TFLOPS** | **1,769×** | 3.005 ms (134×) | `5.5e-32` |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | — | **1.005 ms** | **2.14 TFLOPS** | — | 10.750 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | — | **5.877 ms** | **2.92 TFLOPS** | — | 46.013 ms | — |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | — | **37.642 ms** | **3.65 TFLOPS** | — | 183.593 ms | — |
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
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 512 | 0.409 ms (657 GF) | **0.100 ms** | **2.70 TFLOPS** | **4.11×** | 0.722 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 1024 | 3.212 ms (669 GF) | **0.506 ms** | **4.25 TFLOPS** | **6.35×** | 3.636 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 2048 | 26.226 ms (655 GF) | **2.535 ms** | **6.78 TFLOPS** | **10.34×** | 15.946 ms |
| **RTX 4070 Ti SUPER** (Ada) | `CoopMat` INT8 Tensor Core | 4096 | 198.534 ms (692 GF) | **16.146 ms** | **8.51 TFLOPS** | **12.30×** | 69.807 ms |
| **RTX 4070 Ti SUPER** (Ada) | Universal DP4A (`NO_COOPMAT=1`) | 2048 | 25.205 ms (682 GF) | **8.295 ms** | **2.07 TFLOPS** | **3.04×** | 21.490 ms |
| **GTX 1080** (Pascal, 90 W cap) | Universal DP4A (no Tensor Cores) | 512 | 1.673 ms (160 GF) | **0.718 ms** | **374 GFLOPS** | **2.33×** | 2.972 ms |
| **GTX 1080** (Pascal, 90 W cap) | Universal DP4A (no Tensor Cores) | 1024 | 10.238 ms (210 GF) | **3.633 ms** | **591 GFLOPS** | **2.82×** | 15.116 ms |
| **AMD Radeon iGPU** (RADV, 2 CU) | Universal DP4A (`v_dot4_i32_i8`) | 1024 | 63.741 ms (33.7 GF) | **52.942 ms** | **40.6 GFLOPS** | **1.20×** | 56.237 ms |

### 3. Zero-Code-Change NumPy (`LD_PRELOAD`) at `4096 × 4096`

| Configuration | Wall Time | Effective Throughput |
| --- | ---: | ---: |
| Stock NumPy (Ryzen 7800X3D, AVX-512 OpenBLAS) | 303.32 ms | 453 GFLOPS |
| Stock NumPy + `LD_PRELOAD=build/libcrtblas_shim.so` (RTX 4070 Ti SUPER) | **78.11 ms** | **1.76 TFLOPS** (**3.88×** speedup E2E) |

### Accuracy (Exact Rational Oracle)

Evaluated against exact `fractions.Fraction` dot products:
- **FP64** ($2^{-53}$ units): `crtblas` max error = **0.1134** (`128×128×256`) and **0.1948** (`192×160×512`) vs. NumPy OpenBLAS **1.2551** and **0.7148** (0 raw bit differences vs CPU CRT across all 3 GPUs).
- **FP128** ($2^{-113}$ units): `crtblas` max error = **0.1808** (`48×40×96`, 0/65,280 INT32 mismatches and 0/1,920 raw 128-bit differences across RTX 4070, GTX 1080, AMD RADV, and CPU CRT).

---

## Build

Requires a Vulkan 1.3 driver, Vulkan headers (`libvulkan-dev`), `glslangValidator` (`glslang-tools`), `g++` (with `libquadmath` for `test_qgemm`), and `python3`.

```bash
make -j
```

Build outputs in `build/`:
- `build/libcrtblas.so` — Core C-API Vulkan Ozaki-II library (`crtblas_dgemm` + `crtblas_qgemm`, SPIR-V shaders embedded).
- `build/libcrtblas_shim.so` — Drop-in `LD_PRELOAD` BLAS interceptor (LP64 & ILP64).
- `build/test_crtblas` — Device lister, FP64 verifier, and multi-GPU FP64 benchmark CLI.
- `build/test_edge_cases` — Adversarial FP64 edge-case suite (partial tiles, strides/canaries, subnormals, limit guards).
- `build/test_qgemm` — FP128 (`binary128`) edge-case verifier and GPU vs. multi-threaded CPU `__float128` benchmark CLI.

---

## Usage

### 1. C/C++ API for IEEE-754 `FP128` (`QGEMM`)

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

### 2. Drop-in NumPy / SciPy / PySCF FP64 Acceleration (`LD_PRELOAD`)

```bash
LD_PRELOAD=$PWD/build/libcrtblas_shim.so \
  CRTBLAS_DEVICE=4070 \
  CRTBLAS_VERBOSE=1 \
  python3 tests/test_numpy_shim.py
```

Environment variables:
- `CRTBLAS_DEVICE` — Device index (`0`, `1`, `2`) or case-insensitive substring (`4070`, `1080`, `radv`). Auto-selects the first discrete DP4A GPU if unset.
- `CRTBLAS_MIN_OPS` — Minimum $M \cdot N \cdot K$ to offload to GPU (default: `134217728` $\approx 512^3$). Smaller calls pass through to CPU BLAS.
- `CRTBLAS_MAX_SPREAD` — Dynamic-range safety guard in base-2 exponent bits (default: `32`; `0` disables). Because Ozaki-II scales each row/column by its maximum exponent before truncating to `P` bits, a spread of `S` bits leaves `P - S` bits of precision on the smallest entries; when exceeded (or on NaN/Inf), `crtblas` leaves host `C` untouched and transparently falls back to CPU BLAS.
- `CRTBLAS_NO_COOPMAT=1` — Force the universal DP4A shader even on Tensor Core GPUs.
- `CRTBLAS_VERBOSE=1` — Log per-call timings and exit summary to `stderr`.
- `CRTBLAS_DISABLE=1` — Bypass GPU offload completely.

### 3. Verify & Benchmark Across GPUs

```bash
./build/test_crtblas --list
python3 tests/verify_all_gpus.py 4070 1080 radv
python3 tests/verify_f128_all_gpus.py 4070 1080 radv
./build/test_edge_cases 4070
./build/test_qgemm --bench 4070 7 128 256 512 1024 2048 4096
./build/test_crtblas --bench 4070 7 128 512 1024 2048 4096
```

---

## Algorithm & References

- **FP64 (16 channels):** 16 pairwise coprime moduli $\le 256$ (`256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191`, $M > 2^{125.19}$), 2× `OpUDot` per element for 56-bit splitting, `7×19-bit` signed limb CRT reconstruction.
- **FP128 (34 channels):** 34 pairwise coprime moduli $\le 256$ (`256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103`, $M \approx 2^{254.95} < 2^{255}$), 4× `OpUDot` per element for 120-bit (15-byte) splitting, `6×44-bit` signed `int64` limb CRT reconstruction into 256-bit unsigned magnitude, and single-step exact IEEE-754 `binary128` RNE.
- Both precisions share the exact same `gemm_coopmat.comp` / `gemm_dp4a.comp` INT8 matrix multiplication kernels (`Z = 16` or `Z = 34`).

### References
- K. Ozaki, Y. Uchino, and T. Imamura, *"Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique"*, [arXiv:2504.08009](https://arxiv.org/abs/2504.08009).
- P. Mazumder, A. Calotoiu, and T. Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, arXiv:2609.37693.

## License

Apache-2.0 — see [LICENSE](LICENSE).
