# Precision experiments

These experiments use the [modular addition Transformer](../../docs/fp128-grokking.md) and a separate least-squares problem to study how rounding affects optimization. FP128 training uses crtblas FAST matrix products and binary128 scalar arithmetic. Treat it as a reference trajectory. The FAST input split can discard low bits, and matching a trajectory does not establish a correctly rounded solution.

## Reproduce the results

Run from the repository root. Python 3 can regenerate the charts and the interactive paired report from recorded CSVs without a GPU. Each invocation prints its output directory under `build/`.

```bash
bash experiments/precision/reproduce.sh report
```

Open `paired/report.html` in the output directory to inspect each seed and training step. The [paired summary](paired/summary.csv) and [input hashes](paired/inputs.csv) are also available directly.

For the hardware runs, build the library with `make -j` first. The examples require Linux, GCC with OpenMP and libquadmath, and a Vulkan device supported by crtblas. The gate experiment uses GNU patch. The recorded GPU was a 4070 Ti SUPER on NVIDIA 580.196.07. Set `DEVICE` to another supported device selector as needed. The default selector is `4070`.

```bash
bash experiments/precision/reproduce.sh smoke
bash experiments/precision/reproduce.sh gate
bash experiments/precision/reproduce.sh adam
bash experiments/precision/reproduce.sh lbfgs
bash experiments/precision/reproduce.sh paired
bash experiments/precision/reproduce.sh newton
```

The smoke test checks sampled gradients and runs one L-BFGS update per configuration. The full runs can take tens of minutes. The paired script checks the pilot at steps 0 and 20 before running the new seeds. Exact training trajectories may differ with hardware, compiler, driver and floating-point reduction order.

## First-step ReLU intervention

The [baseline](gate/baseline.log) and [intervention](gate/matched.log) start from the same BF16-grid weights on seed 42. A single training preactivation at sample 2809, unit 37 was negative in FP128 and positive in FP32. Using the FP128 gate for the FP32 backward pass removed four gradient sign flips and reduced the relative first-step weight difference from 7.88e-5 to 3.07e-7. The test only measures one update. The shuffled FP128 run has different examples at the same sample index.

## Late FP32 training

Four runs share weights, Adam moments and the step counter at update 1,400. The [first two](adam/results.csv) compare standard training with a corrected target gradient. The [other two](adam/projected.csv) also center the classifier weight gradient across classes before updating Adam's moments.

| FP32 treatment | Final validation cross-entropy | Lowest sampled accuracy from step 1,800 |
|---|---:|---:|
| Original | 1.099484e-5 | 66.76% |
| Projection only | 4.114364e-7 | 100% |
| Target fix only | 1.497750e-7 | 100% |
| Both | 1.497765e-7 | 100% |

![Validation loss during the four continuations](adam/validation.svg)

The FP32 runs use a separate FP64 evaluation of the logits every ten steps. Use the `train_ce` and `val_ce` columns. The `original_*` columns retain the original reporting formula. The FP128 curve was measured separately every 100 steps. All four FP32 runs finished at 100% accuracy. These interventions were selected after observing instability on this seed and need testing on other initializations.

The [optional patch](adam/adam-ablation.patch) adds `--balance-fp32-from 1400` and `--project-fp32-from 1400` to the original example. The switches only change training. The reproduction script uses a separate driver that also evaluates loss and saves a shared checkpoint. It vectorizes independent output columns while preserving the original summation order within each dot product.

The target fix uses the negative sum of non-target gradients for correctly predicted samples, the identity in [A Fix for Softmax and Cross-Entropy, equation 7](https://arxiv.org/abs/2610.31642). [Grokking or Glitching?](https://arxiv.org/abs/2605.06152) projects per-example logit gradients. The projection-only arm here acts on the aggregated classifier gradient, leaving the hidden-layer gradients unchanged for that step.

## L-BFGS

The [pilot](lbfgs/lbfgs_summary.md) compares FP128, FP64, FP32 and wider scalar accumulation on a SiLU model. The [ten additional pairs](paired/FINDINGS.md) use the [fixed split and endpoint plan](paired/PLAN.md). The FP32 lead in the pilot did not consistently repeat. FP32 uses CPU OpenMP and FP64 uses Vulkan FAST, so the comparison combines precision and backend.

The [trial CSVs](paired/trials) include initialization and every update. Blank crossing times in the summary indicate no crossing by step 400. The first step in a five-step streak at or above 10% is recorded as `sustain10`. Evaluation counts exclude validation. Secant curvature is the ratio of sᵀy to sᵀs for accepted updates. The strong Wolfe indicator is −1 at initialization or without an update.

## Newton stress test

For d = 2⁻ᵏ, minimize half the squared residual with X = [[1,1−d],[1,1+d]], y = [−d,d] and initial weights zero. The exact solution is (−1,1). The second pivot of XᵀX is 2d². At k = 27 binary64 loses it when rounding 2+2d². The [GPU test](newton/gpu_newton.cpp) forms Xᵀ[X,y] with STRICT crtblas, then solves on the CPU in matching precision. The [independent CPU calculation](newton/newton.cpp) produced the same results. This constructed example illustrates a limitation of normal equations. A QR solve avoids forming XᵀX. The test does not measure throughput or Transformer convergence.
