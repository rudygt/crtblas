# Accuracy and numerical contract

It is important to distinguish four separate layers of correctness in Ozaki Scheme II:
1. **Storage format:** Inputs and outputs are standard IEEE-754 `binary64` (8 B) or `binary128` (16 B).
2. **Quantized CRT exactness:** Given the row/column-scaled integer operands, INT32 accumulation, CRT reconstruction, and single-step RNE are **bit-exact** (0 raw bit differences across RTX 4070, GTX 1080, AMD RADV, and CPU CRT oracle).
3. **Input-splitting precision budget:** Each row of $A$ and column of $B$ shares a single exponent scale and is truncated to $P(K)$ bits (`P <= 56` for FP64, `P <= 120` for FP128; `P` decreases as $K$ grows to keep $K \cdot 2^{2P} < M/4$). This leaves at most **3 guard bits** for FP64 ($56 - 53$) and **7 guard bits** for FP128 ($120 - 113$) at $K \le 2048$. Entries smaller than $2^{-(P - W)}$ relative to their row/column max lose trailing bits during splitting — which can lose accuracy under wide intra-row spread, anti-aligned magnitudes, or severe cancellation (e.g., `A = [1, 2^-30 + 2^-56], B = [-2^-30, 1]` in FP64 or `A = [1, 2^-8 + 2^-120], B = [-2^-8, 1]` in FP128).
4. **Explicit accuracy modes (`crtblas_set_accuracy` / `CRTBLAS_ACCURACY`):**

| Mode | Guard | Mathematical Contract |
| --- | --- | --- |
| **`strict`** | Exact per-element dropped-bit check (`CRTBLAS_FLAG_TRUNCATED`) | Zero input-bit truncation allowed. When `CRTBLAS_OK` is returned, the result is the **exact correctly-rounded mathematical product** ($\le 0.5$ ULP of the infinite-precision dot product, immune to cancellation). Falls back whenever any non-zero input bit would be truncated. |
| **`accurate`** *(shim default)* | Error bound of each result (FP64); exponent spread up to `P(K) - 88`, which is `32` at $K \le 2048$ (FP128) | FP64: $|C_{ij} - (AB)_{ij}| \le 2^{-38} \sum_k |A_{ik}| |B_{kj}|$, or a fallback. Tiny inputs are fine as long as no result depends on them. |
| **`fast`** *(raw C-API default)* | NaN/Inf & hardware/K limits only | Standard Ozaki-II normwise-accurate mode ($|C_{ij} - (AB)_{ij}| \lesssim K \cdot 2^{-P(K)} \|A_i\|_\infty \|B_j\|_\infty$). Still sets `CRTBLAS_FLAG_TRUNCATED` in `timing.flags` for caller diagnostics. |

### How `accurate` checks FP64 results

A row of $A$ or column of $B$ whose exponents differ by at most $P(K) - 40$ (`16` at $K \le 2048$) keeps at least 39 bits of every entry, which already gives the bound in the table. Most real data has a wider spread, because a single tiny entry is enough. Then the result itself decides:

- Splitting changes $C_{ij}$ by at most $2^{-P}$ times the scaled sum $\sum_k |B_{kj}|$ if row $i$ of $A$ lost bits, plus the same for $\sum_k |A_{ik}|$ if column $j$ of $B$ did.
- One extra INT8 product of the top 7 bits of $|A|$ and $|B|$, next to the 16 residue products, gives a lower limit for $\sum_k |A_{ik}| |B_{kj}|$.
- If the first exceeds $2^{-38}$ times the second for any element, the whole product falls back.

Both limits are on the safe side, so a product can be refused although its result would have been accurate, but not the other way around. The extra product costs about 2–7% on an RTX 4070 Ti SUPER, including transfers. `ZGEMM` checks each of its four real products.

Accepted: random and orthogonal matrices, $X^T X$ with columns in different units, and the products of a crystal RPA calculation in PySCF. Refused: products where large entries of $A$ only meet tiny entries of $B$, such as features in mixed units times their coefficients, and tensors with many results that are zero except for noise, such as molecular DF-MP2. For the last kind, `fast` is usually the right choice.

If the shim or the FlexiBLAS plugin sees several refusals in a row, it sends the next large products straight to the CPU, tries again now and then, and prints one message.

### Checking the GPU

An overclocked GPU, faulty memory or a driver error can change a result without any message. `crtblas` can check its products on the GPU. This is off by default. A product found to be wrong returns `CRTBLAS_ERR_CORRUPTED`.

| Mode | C | Python | Environment |
| --- | --- | --- | --- |
| Fast | `crtblas_set_verify(ctx, CRTBLAS_VERIFY_FAST)` | `Device(verify="fast")` | `CRTBLAS_VERIFY=fast` |
| Full | `crtblas_set_verify(ctx, CRTBLAS_VERIFY_FULL)` | `Device(verify="full")` | `CRTBLAS_VERIFY=full` |

- **Fast:** each result is first a whole number of at most $K \cdot 2^{2P}$, a small part of the range that the remainders can represent. A wrong remainder mostly moves it out of this limit, which takes one comparison to see. In tests with random flipped bits and `K` from 256 to 8192, this found 55 to 99% of single wrong sums, and all cases with 16 wrong sums in a row. It misses errors that are the same in all channels, such as a missing part of a product.
- **Full:** also uses [Freivalds' method](https://doi.org/10.1007/3-540-09526-8_5). It adds up the INT32 sums of all channels, multiplied by random numbers, and computes the same total from the remainders of $A$ and $B$, which is much less work than the product. All of these are whole numbers, so the totals must be equal, without any tolerance. The chance to miss wrong sums is below $2^{-25}$ for each product, whichever and however many are wrong, if the random numbers are independent.
- **Not covered:** transfers, the rounding of the result, and `solve_spd`. The full check starts from the remainders, so it does not find errors in the conversion to them.

See [`shaders/verify.glsl`](../shaders/verify.glsl). Additional GPU time on an RTX 4070 Ti SUPER, measured in December 2026, without transfers:

| `N` | Fast, `FP64` | Fast, `FP128` | Full, `FP64` | Full, `FP128` |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 3.2% | 1.3% | 33% | 40% |
| 1024 | 2.7% | 0.4% | 24% | 17% |
| 2048 | 2.1% | 0.2% | 13% | 12% |
| 4096 | 1.5% | 0.1% | 8% | 8% |

### Other guarantees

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
