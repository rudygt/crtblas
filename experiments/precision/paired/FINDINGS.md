# The pilot's FP32 lead did not consistently repeat

Ten new weight initializations, each shared between FP32 and FP64, were tested on the same modular addition split as the pilot. The pilot itself was excluded. Both methods used full-batch L-BFGS for 400 updates with validation at each step. The 10% threshold measures early learning. It does not establish grokking or convergence.

| Endpoint | FP32 | FP64 |
|---|---:|---:|
| Reached 10% by update 400 | 8/10 | 9/10 |
| Reached 10% first | 4/10 | 5/10 |
| Began a five-step streak at or above 10% first | 4/10 | 5/10 |
| Median final accuracy | 32.70% | 33.23% |
| Median final validation cross-entropy | 2.274 | 2.254 |
| Median runtime, with validation every step | 101.8 s | 58.8 s |

Seed 1045 stayed below 10% in both runs. Seed 1048 reached it only in FP64. The two-sided exact sign test on nine decisive pairs gives p = 1.0. This small experiment cannot establish equivalence. In the eight pairs where both reached 10%, the median paired difference was zero steps. Counting objective evaluations instead, FP64 reached the threshold with fewer evaluations in five of those eight and FP32 in three.

The largest final gap was seed 1048 (26.74% FP64, 2.48% FP32). Seed 1049 went the other way (60.86% FP64, 67.84% FP32). For seed 1044, FP64 crossed only four steps earlier and ended 23.61 percentage points higher. The two measures capture different parts of training.

All 8,000 accepted updates passed the logged strong Wolfe checks in their own arithmetic. No curvature update was skipped, and no search direction was reset. This does not imply identical line searches. Seed 1051 took 10 fewer steps in FP32 to reach 10% but used one more objective evaluation.

An identical split across all seeds limits generalization to other training sets. FP32 uses CPU OpenMP while FP64 uses Vulkan FAST. Timing comparisons are specific to those implementations. A useful follow-up would compare both precisions on the same backend with identical reduction order, tracking where the first line-search or direction differences arise for seeds 1048 and 1049.
