# Flat ice crystal demo

How does a flat ice crystal scatter light? The page runs the same calculation in `FP64` and in `FP128`. Up to an axis ratio of about 2.5:1, both settle on the same answer. For flatter crystals, `FP64` never settles, and `FP128` does.

- `tmatrix.js`: the T-matrix method for light along the axis of an oblate spheroid (size parameter 25, refractive index 1.311). One code for both precisions.
- `f128.js`: `FP128` numbers on the CPU, with 128 bits and any exponent.
- `gpu.js`: the matrix products in `FP128` on the GPU, with [`../crtblas-webgpu.js`](../crtblas-webgpu.js).
- `demo.js`, `index.html`: the page.

`make check-web` compares the results with those of [`examples/scattering.py`](../../examples/scattering.py), a separate program that was checked against NASA's. For ratios of 1, 2.5 and 4, the extinction agrees to 0.01 % or better, and the brightness to the side and backwards to 0.2 % or better.

To try it, run `python3 -m http.server -d web` and open `http://localhost:8000/scattering/`. Without WebGPU, everything runs on the CPU.

## Is it fair to `FP64`?

- Both sides use the same formulas ([Somerville, Auguié and Le Ru, 2011](https://doi.org/10.1364/OL.36.003482)), the same points and the same solver. These formulas lose fewer digits than the usual ones.
- The page tries all orders and shows the best `FP64` result, although only the `FP128` result can tell which one that is.
- "Settled" means that one more order changes the extinction and the scattering by less than 0.1 %. NASA's program and pytmatrix stop in a similar way.
- Some `FP64` methods for spheroids avoid the problem, for example `stable = true` in [TransitionMatrices.jl](https://github.com/JuliaRemoteSensing/TransitionMatrices.jl). The page says so.
