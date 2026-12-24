# Training a Small Transformer in IEEE-754 Binary128 (`FP128`): A Reference for Low-Precision Failures

An experimental study using `crtblas` GPU-resident `QGEMM` (`crtblas_qgemm_dev`) and `DGEMM` (`crtblas_dgemm_dev`) to train a 1-layer modular-arithmetic Transformer ([`examples/fp128_grokking.cpp`](../examples/fp128_grokking.cpp)) across five numerical regimes from **bit-identical initial weights and dyadic hyperparameters**.

**Scope:** everything here comes from one weight initialization (seed 42) and one data split. The step at which a run groks also varies between runs of the same precision, so treat differences of less than about 100 steps as noise.

## Setup

- **Task:** Full-batch modular addition $(a + b) \bmod 97$ (`B_train = 3,763` = 40%, `B_val = 5,646` = 60%).
- **Architecture:** Nanda-style 1-layer Transformer (`V = 98`, `T = 3`, `D = 128`, `H = 4`, `D_MLP = 512`, `222,592` parameters, no LayerNorm, ReLU MLP, unembedding at the `=` position).
- **Bit-identical initialization & hyperparameters:**
  - All initial weights rounded onto the exact `BF16` grid (biases `0.0`), so the starting weights are bit-identical across `BF16`, `FP32`, `FP64`, and `FP128`.
  - Exact dyadic AdamW hyperparameters: `lr = 2^-10` (`0.0009765625`), `beta1 = 7/8`, `beta2 = 63/64`, `eps = 2^-27` (`7.45058e-9`), decoupled `wd = 1.0`.
- **Gradient verification:** Central finite-difference check in `FP128` (`h = 10^-12`) on a reduced model (9,120 parameters), 3 entries in each of the 11 parameter tensors, with `worst_rel_err = 3.00e-18`.
- **Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`CoopMat=1`), `CRTBLAS_ACCURACY_FAST`.

### Five Regimes

1. **`FP128`** — Reference trajectory with 34 digits (`__float128` + `libquadmath` + GPU `crtblas_qgemm_dev`). `FAST` products can drop low input bits, so this is not an exact solution.
2. **`F128-S`** — Identical `FP128` training with all 3,763 training samples randomly permuted (batch-order test).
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

*The `val` columns and disagreements use the steps logged every 100 steps. Peak `max|dLogit|` covers the first 64 validation samples, and includes shifts common to all classes, which softmax ignores.*

*\*`FP32` then collapsed to `66.8%` at step 1850 and recovered; see finding 4. The `78×` and `75×` ratios are for step 3000, while both runs are still recovering, and depend on where the runs stop.*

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

### 1. Shuffling the Samples Changes `FP128` Training by Less Than `1e-30`
Permuting all 3,763 training samples (`F128-S`) changed the final weights by **`8.73e-31`** (relative L2 norm), with no prediction differences at the 31 logged steps. `FP64` also made exactly the same predictions as `FP128` at every logged step, so for this task `FP64` is already a sufficient reference.

This does not bound the error of the `FP128` trajectory itself. `crtblas` adds up each matrix product exactly in integers, so sample order mostly affects the sums done on the CPU, and an error common to both runs stays invisible.

### 2. Comparing Two Runs Shows Where Rounding Error Enters
The difference between two high-precision runs grows about 100× in the first 100 steps, then ever more slowly. During grokking, the growth rises a second time. An earlier version of this document read that rise as a Lyapunov exponent peak at the grokking transition. **That was wrong: it is new rounding error from the softmax gradient.**

The target-class gradient is `p_y - 1`. As the loss shrinks, `p_y` approaches 1 and the subtraction cancels, so its relative error grows, and Adam scales the small gradients up. Computing the same value as minus the sum of the other classes' probabilities (`--accurate-grad`) avoids the cancellation. This removes the rise in both precisions:

| Growth of the difference | `FP128`, standard | `FP128`, accurate | `FP64`, standard | `FP64`, accurate |
|---|---:|---:|---:|---:|
| `100 → 200` | `×2.42` | `×2.42` | `×2.26` | `×2.47` |
| `1000 → 1100` | `×1.22` | `×1.11` | `×1.21` | `×1.08` |
| `1300 → 1400` | `×1.73` | `×1.06` | `×1.76` | `×1.04` |
| `1400 → 1500` | `×1.61` | `×1.04` | `×1.55` | `×1.03` |
| `1000 → 1700` | `×15.9` | `×1.53` | `×15.2` | `×1.33` |
| Difference at step 1700 | `4.61e-31` | `6.37e-32` | `5.00e-13` | `7.08e-14` |

*Each pair is a run and the same run with shuffled training samples, and `dW` is their relative L2 distance. The first column is from the 3,000-step runs above; the others are in [`docs/data/fp128_grokking_pairs.csv`](data/fp128_grokking_pairs.csv). One initialization and one shuffle.*

The model groks at the same steps with either gradient. So the rise says nothing about the training dynamics at the transition: it only shows that the standard gradient loses digits once the loss is small, in `FP128` just as in `FP64`.

A second implementation (PyTorch, `FP64`) agrees. When only the steps from 1000 on are shuffled, the difference at step 1900 is `6.6e-13` with the standard gradient and `5.4e-16` with the accurate one, about 1,200× smaller. Without weight decay the model never groks, yet the standard gradient produces the same rise. The scripts for these PyTorch runs are not in this repository.

### 3. The First `FP32` Error Is One ReLU Decision, but It Does Not Explain the Later Divergence
`FP32` step-0 logits match `FP128` to `4.64e-7`, but after **step 1** the weights differ by **`7.88e-5`**. The [ReLU intervention](../experiments/precision/README.md#first-step-relu-intervention) traces nearly all of this to one preactivation: `-6.0e-9` in `FP128`, `+1.3e-8` in `FP32`. The wrong gate flips the sign of four tiny gradients. Adam normalizes each by `g / (|g| + eps)`, which turns it into a nearly full step in the wrong direction. With the `FP128` gate, there are no sign flips and the difference drops to `3.07e-7`.

That event does not cause the later divergence. In separate CPU runs, correcting the gate barely changes it, and an `FP64` run whose starting weights are nudged by `1e-7` diverges just as much:

| Run | `dW` at step 1 | `dW` at step 100 | `dW` at step 1000 | First step with `≥99%` val |
|---|---:|---:|---:|---:|
| `FP64` | — | — | — | 1360 |
| `FP64`, weights nudged by `1e-7` | `7.88e-05` | `9.83e-02` | `3.22e-01` | 1410 |
| `FP32` | `7.88e-05` | `9.95e-02` | `3.27e-01` | 1440 |
| `FP32`, first gate corrected | `3.07e-07` | `9.13e-02` | `3.07e-01` | 1440 |
| `BF16` | `1.68e-03` | `1.41e-01` | `4.05e-01` | 1740 |

*These runs were logged every 10 steps. `dW` is relative to the `FP64` run.*

`FP32`'s delay of 80 steps is close to the 50 steps caused by the nudge. **`BF16`'s delay of 380 steps is much larger** and is not explained here. More seeds are needed to tell whether it is systematic.

### 4. After Grokking, `FP32` Softmax Saturates and Accuracy Collapses
When `p_y` rounds to `1.0f`, the target-class gradient `p_y - 1.0f` becomes zero, but the gradients of the other classes remain. The classifier weights then drift in a direction common to all classes. At step 1810, this affects 1,429 of the 3,763 training samples.

- **`FP32`:** training loss rises from `1.7e-7` at step 1810 to `1.84` at step 1850, and validation accuracy falls to **66.8%**. It is back at 100% by step 2000. The logs every 100 steps miss most of this. In a CPU run continued to step 4500, a second, smaller collapse follows near step 3500 (98.5%).
- **`BF16`:** its softmax also runs in `FP32`. In a CPU run logged every 10 steps, training loss peaks at `3.2e-2` at step 1940, with 94.5% validation accuracy.
- **`FP128`, `F128-S` and `FP64`** stay smooth.

Switching `FP32` to the accurate target gradient at step 1400 removes the collapse and brings the final validation loss within about 7% of `FP128`. See [the late `FP32` experiment](../experiments/precision/README.md#late-fp32-training).

This mechanism and its fix are already published: [Prieto et al., *Grokking at the Edge of Numerical Stability*](https://arxiv.org/abs/2501.04697), [*Grokking or Glitching?*](https://arxiv.org/abs/2605.06152) and [*A Fix for Softmax and Cross-Entropy*](https://arxiv.org/abs/2610.31642). The runs here confirm it against an `FP128` reference.

## Reproducing

```bash
g++ -O3 -std=gnu++20 -fopenmp -Iinclude examples/fp128_grokking.cpp \
    -Lbuild -lcrtblas -lquadmath -Wl,-rpath,'$ORIGIN' -o build/fp128_grokking

# 1. Verify analytical FP128 gradients against central finite differences
./build/fp128_grokking --device 4070 --gradcheck

# 2. Run the full 5-precision experiment
./build/fp128_grokking --device 4070 --steps 3000 --log-every 100 --frac 0.40 --wd 1.0 \
    --csv build/grok_results.csv

# 3. Compare a run with its shuffled copy, with the accurate target gradient (finding 2)
./build/fp128_grokking --device 4070 --steps 1700 --log-every 100 --pair fp128 --accurate-grad \
    --csv build/pair.csv
```
