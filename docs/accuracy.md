# Accuracy and numerical contract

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

The `strict` guarantee covers the product $op(A) \, op(B)$. Applying `alpha` and `beta` afterwards is ordinary FP64 arithmetic, so the final result is correctly rounded only for `alpha = 1`, `beta = 0`.

For `ZGEMM`, `strict` rounds the real and imaginary parts of the product correctly, each on its own. It computes each part as one real product with inner dimension $2K$, for example $[A_r, -A_i] \, [B_r; B_i]$, so it falls back above $K = 65535$ and checks for lost bits over the real and imaginary parts together. The other modes add two separately rounded real products per part, so a part that nearly cancels has an error relative to those products, not to itself.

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
