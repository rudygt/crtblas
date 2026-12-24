# L-BFGS on addition modulo 97

Seed 42, 3,763 training pairs, 5,646 validation pairs, SiLU, full batch, 50 history pairs, 400 steps, validation every 20 steps. All four runs used the example command's 0.001 L2 coefficient. GPU runs used crtblas FAST on RTX 4070 Ti SUPER, FP32 used CPU OpenMP. The reduced FP128 gradient check tested three entries per tensor with a worst relative error of 9.687e-19.

![Validation accuracy](lbfgs_accuracy.svg)

| Precision | First checkpoint at 10% or higher | Final validation accuracy | Validation CE | Evaluations | Seconds |
|---|---:|---:|---:|---:|---:|
| FP128 | 360 | 20.01% | 2.8146 | 431 | 737.1 |
| FP64 | 360 | 17.27% | 2.9729 | 436 | 34.3 |
| FP32 | 300 | 24.03% | 2.2452 | 431 | 72.6 |
| FP32 with FP64 loss and penalty sums | 300 | 24.03% | 2.2452 | 431 | 71.2 |

The control changes the accumulators for the sum of sample losses and squared penalized weights. Gradient calculations and L-BFGS vector operations remain FP32. The step-zero objective gap versus FP128 fell from 9.38e-5 to 1.65e-7. The earlier FP32 accuracy increase persisted.

No run logged a line-search failure, curvature skip or direction reset. None reached training saturation. Results describe one split and initialization. Backends differ and no optimizer precision floor was demonstrated. The next controlled comparison should use paired seeds and a common backend for precision ablations.
