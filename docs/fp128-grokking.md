# Training a Transformer in IEEE-754 Binary128 (`FP128`): Grokking, Lyapunov Chaos, and Low-Precision Failure Modes

An experimental study using `crtblas` GPU-resident `QGEMM` (`crtblas_qgemm_dev`) and `DGEMM` (`crtblas_dgemm_dev`) to train a 1-layer modular-arithmetic Transformer ([`examples/fp128_grokking.cpp`](../examples/fp128_grokking.cpp)) across five numerical regimes from **bit-identical initial weights and dyadic hyperparameters**.

## Setup

- **Task:** Full-batch modular addition $(a + b) \bmod 97$ (`B_train = 3,763` = 40%, `B_val = 5,646` = 60%).
- **Architecture:** Nanda-style 1-layer Transformer (`V = 98`, `T = 3`, `D = 128`, `H = 4`, `D_MLP = 512`, `222,592` parameters, no LayerNorm, ReLU MLP, unembedding at the `=` position).
- **Bit-identical initialization & hyperparameters:**
  - All initial weights rounded onto the exact `BF16` grid (biases `0.0`), so step 0 is bit-identical across `BF16`, `FP32`, `FP64`, and `FP128`.
  - Exact dyadic AdamW hyperparameters: `lr = 2^-10` (`0.0009765625`), `beta1 = 7/8`, `beta2 = 63/64`, `eps = 2^-27` (`7.45058e-9`), decoupled `wd = 1.0`.
- **Gradient verification:** Central finite-difference check in `FP128` (`h = 10^-12`) passed across all 11 parameter tensors with `worst_rel_err = 3.00e-18`.
- **Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`CoopMat=1`), `CRTBLAS_ACCURACY_FAST`.

### Five Regimes

1. **`FP128`** — Exact 34-digit oracle (`__float128` + `libquadmath` + GPU `crtblas_qgemm_dev`).
2. **`F128-S`** — Identical `FP128` training with all 3,763 training samples randomly permuted (batch-order invariance test).
3. **`FP64`** — IEEE-754 `double` + GPU `crtblas_dgemm_dev`.
4. **`FP32`** — IEEE-754 `float` (deterministic OpenMP `SGEMM`).
5. **`BF16`** — Standard mixed precision (`BF16` matmul/activation inputs, `FP32` accumulation, softmax, and master weights).

## Results (3,000 Steps)

Full per-100-step logs are saved in [`docs/data/fp128_grokking_results.csv`](data/fp128_grokking_results.csv).

| Regime | Runtime | `≥99%` val | `100.0%` val | Final `tr_loss` | Final `va_loss` | Final `dW` vs `FP128` | Peak `max\|dLogit\|` | Max Val Disagreements (`/5646`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FP128`** | 647.7 s | **1400** | **1700** | `6.85e-8` | **`1.40e-7`** | — | — | — |
| **`F128-S`** | 589.8 s | **1400** | **1700** | `6.85e-8` | **`1.40e-7`** | **`8.73e-31`** | **`3.31e-28`** | **`0`** |
| **`FP64`** | 138.2 s | **1400** | **1700** | `6.85e-8` | **`1.40e-7`** | **`2.75e-10`** | **`5.99e-8`** | **`0`** |
| **`FP32`** | 408.9 s | 1500 | 1800* | `3.34e-6` | `1.10e-5` (**78×**) | **`0.876`** | **`227.3`** | **`1,874`** (33.2%) |
| **`BF16`** | 421.2 s | 1800 | 2300 | `2.40e-6` | `1.05e-5` (**75×**) | **`0.789`** | **`205.4`** | **`2,445`** (43.3%) |

*\*`FP32` reached `100.0%` at step 1800, then regressed to `99.9%` (6 errors) at step 1900 during its softmax-saturation slingshot.*

### Key Checkpoints

| Step | `FP128` / `F128-S` / `FP64` `va_acc` | `FP32` `va_acc` | `BF16` `va_acc` | `dW_F128S` | `dW_FP64` | `dW_FP32` | `dW_BF16` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.0% | 1.0% | 1.0% | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| 1* | 0.9% | 0.9% | 0.9% | `1.20e-35` | `1.56e-15` | `7.88e-05` | `1.68e-03` |
| 10* | 0.4% | 0.4% | 0.4% | `3.76e-35` | `1.79e-15` | `1.62e-03` | `5.89e-03` |
| 100 | 7.4% | 7.1% | 7.8% | `2.65e-33` | `1.83e-13` | `9.95e-02` | `1.41e-01` |
| 500 | 37.2% | 36.6% | 35.8% | `1.39e-32` | `7.44e-13` | `2.32e-01` | `2.96e-01` |
| 1000 | 69.0% | 61.4% | 51.4% | `2.91e-32` | `2.34e-12` | `3.27e-01` | `4.05e-01` |
| 1500 | 100.0% | 99.5% | 95.0% | `2.28e-31` | `4.46e-11` | `3.82e-01` | `4.89e-01` |
| 1900 | 100.0% | 99.9% | 99.6% | `5.84e-31` | `1.37e-10` | `4.57e-01` | `5.73e-01` |
| 2000 | 100.0% | 100.0% | 99.6% | `6.44e-31` | `1.56e-10` | `4.44e-01` | `5.82e-01` |
| 2500 | 100.0% | 100.0% | 100.0% | `8.21e-31` | `2.32e-10` | `6.48e-01` | `6.38e-01` |
| 3000 | 100.0% | 100.0% | 100.0% | `8.73e-31` | `2.75e-10` | `8.76e-01` | `7.89e-01` |

*\*Steps 1 and 10 measured via `--steps 10 --log-every 1` from the identical seed.*

## Four Findings

### 1. 30-Digit Batch-Order Invariance in `FP128`
Shuffling the order of all 3,763 training samples (`F128-S`) produced a relative weight difference of **`8.73 × 10⁻³¹`** after 3,000 steps — matching the unshuffled oracle to over 30 decimal digits with `0 / 5,646` prediction disagreements at every step.

### 2. Direct Measurement of the Grokking Phase-Transition Lyapunov Peak
Because `F128-S` (`10⁻³⁵`) and `FP64` (`10⁻¹⁵`) both remain strictly inside the linear perturbation regime despite being **20 orders of magnitude apart**, both measure the same finite-time Lyapunov exponent $\lambda = \frac{1}{100} \ln\frac{dW_{t+100}}{dW_t}$ across training:

| Window | Phase | `F128-S` growth (`λ / step`) | `FP64` growth (`λ / step`) | `va_acc` |
|---|---|---:|---:|---:|
| `100 → 200` | Memorization | `×2.42` (`+0.0088`) | `×2.25` (`+0.0081`) | `7.4% → 25.0%` |
| `500 → 600` | Plateau | `×1.20` (`+0.0018`) | `×1.17` (`+0.0016`) | `37.2% → 40.8%` |
| `1100 → 1200` | **Grokking surge** | `×1.37` (`+0.0031`) | `×1.98` (`+0.0068`) | `83.3% → 93.3%` |
| `1300 → 1400` | **Grokking surge** | `×1.73` (`+0.0055`) | `×1.71` (`+0.0053`) | `97.6% → 99.5%` |
| `2500 → 2600` | Grokked basin | `×1.00` (`+0.0000`) | `×1.04` (`+0.0004`) | `100.0%` |
| `2900 → 3000` | Grokked basin | `×1.00` (`-0.0000`) | `×1.02` (`+0.0002`) | `100.0%` |

This phase-transition Lyapunov peak is completely invisible in `FP32` and `BF16` because both saturate nonlinearly (`dW > 0.3`) before grokking begins.

### 3. Early Failure Mode: Adam Step-1 Sign-Flip Amplification
Although `FP32` step-0 logits match `FP128` to `4.64e-7`, `dW_FP32` jumps to **`7.88e-5`** on **step 1** (`5 × 10¹⁰×` larger than `FP64`'s `1.56e-15`) and reaches **`0.0995` (10%)** by step 100. In Adam with `eps = 2⁻²⁷ ≈ 7.45e-9`, any coordinate whose true gradient is `~10⁻⁸` and flips sign under `B = 3,763` FP32 summation rounding gets normalized by `g / (|g| + eps) ≈ ±1` into a full `±lr` opposite-sign step (`2·lr / ||W|| ≈ 4.7e-5` per flipped parameter). Those flips cascade across ReLU boundaries, knocking `FP32` and `BF16` onto distinct weight solutions (`dW ≈ 0.79–0.88`) and delaying grokking by 100–600 steps.

### 4. Late Failure Mode: Post-Grokking Softmax Saturation Slingshot
Under `wd = 1.0`, the true regularized equilibrium sits at `tr_loss ≈ 6.85e-8` — right below `FP32` machine epsilon (`1.19e-7`). Once `FP32` and `BF16` reach `tr_loss ~ 3e-7`, `p_y` rounds to `1.0f` in FP32 softmax (`p_y - 1.0f == 0.0f`), zeroing the data gradient while weight decay continues shrinking weights. Both `FP32` (`3.26e-7 → 1.10e-3`, **15,000× spike**) and `BF16` (`3.81e-7 → 1.41e-4`, **370× spike**) experience violent slingshots and finish **~75× worse in validation loss** than `FP128`/`FP64`, whereas `FP128`, `F128-S`, and `FP64` remain completely smooth.

## Reproducing

```bash
g++ -O3 -std=gnu++20 -fopenmp -Iinclude examples/fp128_grokking.cpp \
    -Lbuild -lcrtblas -lquadmath -Wl,-rpath,'$ORIGIN' -o build/fp128_grokking

# 1. Verify analytical FP128 gradients against central finite differences
./build/fp128_grokking --device 4070 --gradcheck

# 2. Run the full 5-precision experiment
./build/fp128_grokking --device 4070 --steps 3000 --log-every 100 --frac 0.40 --wd 1.0 \
    --csv build/grok_results.csv
```
