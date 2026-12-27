# Potential directions for crtblas

**Where do extra digits change a result that somebody needs?** These are ideas,
with what the first tests in December 2026 showed. The strongest one so far is
light scattering by dust: `FP128` reaches large flat and long particles for
which `FP64` gives no result.

An older gaming GPU is enough. In the [repository benchmarks](benchmarks.md),
a GTX 1080 solved a dense system of 2,000 unknowns in 0.69 seconds, compared
with 6.8 seconds for FLINT on 16 CPU threads at comparable accuracy. The same
card lost to the CPU on the FP64 PySCF coronene benchmark. So look for dense
calculations where the digits matter, and not only for large ones.

| Direction | What the tests showed | Next step |
| --- | --- | --- |
| 1. Light scattering by dust | `FP128` covers 97 % of the surface of a measured dust sample for flat particles, `FP64` 79 % | More samples, such as volcanic ash |
| 2. Predictions from exact simulations | 7,000 times more accurate with 2 inputs, no gain with 6 | Scattered points in irregular shapes, against the best `FP64` methods |
| 3. Digital filters | 61 dB better than SciPy's `firls`, but another `FP64` method is as good | Reference cases for filter software |
| 4. Library of reference results | Not started | One dataset that researchers want |
| 5. Lattice physics | Needs the digits, but the known example has only 32 × 32 matrices | Find somebody with larger ones |

[Ideas that did not work out](#ideas-that-did-not-work-out) are at the end.

The accuracy tests of the filters, the integration weights and the small
scattering example used Mesa's CPU driver. They say nothing about speed.

## 1. Light scattering by atmospheric dust

[EARLINET researchers](https://acp.copernicus.org/articles/18/15879/2018/)
use lidar ratios and depolarization to help identify mineral dust. If a
scattering program fails on large, flat particles, dropping those cases from
a size average could bias the answer. How large is that effect?

The branch [feat/feldspar-comparison](https://github.com/rudygt/crtblas/tree/feat/feldspar-comparison/examples/atmosphere)
has the programs, the data and the details of two tests:

- **54 synthetic particles** at 355, 532 and 1064 nm. The `FP64` variant fails
  for 4 flat ones. Leaving them out changes the mean extinction of the flat
  particles at 355 nm by −57 %. The results with a tighter tolerance agree with
  an independent program, [scatrs](https://usask-arg.github.io/scatrs/), to
  about 10⁻⁸. scatrs also uses extra digits and solves all 54 cases.
- **Measured feldspar dust** in red light. A fitted mixture of flat and long
  shapes comes close to the laboratory curves, and spheres don't. If the sizes
  without an `FP64` result are left out, the brightness at 5° falls by 9 % for
  an equal mixture of shapes, and by 22 % for flat particles with an axis ratio
  of 3. It was measured to 0.7 %. But a new fit of the shapes hides most of the
  difference, and the uncertain refractive index matters as much at some angles.

So `FP128` lets a model include the large flat and long particles. It doesn't
show that existing dust models are wrong. Real dust is irregular, which is a
separate source of uncertainty.

### A small example

Three flat spheroids with an axis ratio of 3 and a refractive index of
1.53 + 0.003i. The size is 2π times the equal-volume radius divided by the
wavelength. The target error estimate was 0.001.

| Size | FP64 variant | Mixed FP128, estimated error | Extinction | Extinction on tighter run |
| ---: | ---: | ---: | ---: | ---: |
| 10 | passed | 0.000188 | 952.371424 | 952.371797 |
| 18 | failed | 0.000481 | 2980.148416 | 2980.162652 |
| 23 | failed | 0.000646 | 4562.852799 | 4562.895465 |

Extinction is the orientation-averaged cross section in squared model units
with wavelength 2π. At size 23, changing the requested tolerance to 0.00001
and increasing the integration density changed extinction by 0.00094%.
This checks convergence of one observable. Backscatter and depolarization
need separate checks, especially near zeros.

Run this in a fresh Python process from the repository root. The FP64
comparison temporarily changes the example's arithmetic and uses NumPy for
products and solves. Its exception text still refers to FP128.

```python
import math
import numpy as np
import crtblas
from examples import scattering as sc

class Double:
    matmul = staticmethod(np.matmul)
    solve = staticmethod(np.linalg.solve)

with crtblas.Device() as gpu:
    for dtype, backend, tol, density in [
        (np.float64, Double(), 1e-3, 2),
        (crtblas.quad, gpu, 1e-3, 2),
        (crtblas.quad, gpu, 1e-5, 4),
    ]:
        sc.quad = dtype
        sc.gauss.cache_clear()
        for size in (10, 18, 23):
            particle = sc.Scatterer(backend, radius=size, wavelength=2*math.pi,
                                    m=1.53+0.003j, axis_ratio=3, ddelt=tol, ndgs=density)
            try:
                ext, scatter = particle.random_cross_sections()
                print(dtype, tol, size, ext, scatter, particle.tmatrix.error)
            except ArithmeticError:
                print(dtype, tol, size, "did not converge")
```

## 2. Predictions from exact simulations

An engineering team might run an expensive wind turbine simulation at a
few hundred settings, then fit a Gaussian process to predict the power at
other settings. Nearby runs can produce nearly identical rows in the kernel
matrix. A common way to stabilize the solve is to add a small value to the
diagonal, called a nugget. This can change the fitted model, even when the
simulation is deterministic.

**Does the choice of nugget change which design looks best?** Start with
wind turbine layouts. The same test could apply to solar collector geometry,
battery models or materials simulations. The [Alan Turing Institute's
mogp-emulator](https://github.com/alan-turing-institute/mogp-emulator)
is a potential comparison project. This [study of numerical stability in
Gaussian process models](https://www.math.mun.ca/rhaynes/Ranjan_Haynes_Karsten-1.pdf)
discusses the trade-offs involved.

### What the first test showed

Both test functions are smooth and exact. The model was a Gaussian kernel,
with the best length and nugget for each precision, also with a truncated
singular value decomposition for `FP64`. The error is the root mean square
error at 128 or 256 other points, relative to the variation of the function.

| Function | Samples | Best `FP64` | Best `FP128` |
| --- | ---: | ---: | ---: |
| 2 inputs, exp(−x) sin(5xy) + 1/(1 + x + 2y²) | 400 | 1.5 × 10⁻⁶ | 2.2 × 10⁻¹⁰ |
| 6 inputs, voltage of an electronic circuit | 600 | 0.0009 | 0.0010 |

With 6 inputs, there are too few samples to describe the function, and more
digits cannot replace them. So this is for few inputs, exact data and more than
about 6 wanted digits. If the sample points can be chosen freely, Chebyshev
polynomials in `FP64` may be as good.

### Next experiment

Use scattered points in an irregular shape, and compare with the best `FP64`
methods for that. For larger problems, [`solve_spd`](python.md#more-digits-than-fp128)
helps where `FP128` is not enough. Keep genuine observation noise in the model:
more digits cannot resolve physical uncertainty.

## 3. Design and test filters for weak signals

A radio telescope needs to separate weak signals from much stronger signals
in neighboring frequency bands. The [CosmoCube spectrometer study](https://academic.oup.com/rasti/article/doi/10.1093/rasti/rzae061/7932341)
discusses leakage between channels. Software-defined radio developers and
instrument designers face a similar problem. A filter designed once in
high precision can be distributed as ordinary FP64 coefficients.

Run [`python examples/fir.py`](../examples/fir.py) with SciPy installed. The example designs a
511-tap low-pass filter for decimation by four. It uses equal weights, a
passband ending at 7/32 of Nyquist and a stopband starting at 9/32.
The [least-squares objective](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.firls.html)
leaves the transition band unconstrained.

| Design | Peak passband amplitude error, dB | Peak stopband gain, dB | Maximum gain anywhere, dB |
| --- | ---: | ---: | ---: |
| SciPy firls | −145.6 | −160.8 | +3.32 |
| Direct FP64 QR with quadrature | −222.4 | −221.8 | 0.00 |
| crtblas design, FP64 taps | −222.4 | −221.8 | 0.00 |
| Same design, FP32 taps | −160.0 | −151.4 | 0.00 |

All responses were evaluated in FP64 on a grid including both band edges.
The figures are sampled peaks relative to unity. The SciPy result can vary
with the BLAS/LAPACK build. Its largest gain was inside the unconstrained
transition band. This could matter for headroom even if the band is discarded.

The FP128 path integrates the cosine products analytically and solves a
256 × 256 system. The independent QR calculation avoids forming the normal
equations. Both give the same band errors to 0.1 dB, with about 61 dB more
stopband rejection than this run of SciPy's `firls`. Rounding just the taps
to FP32 loses about 70 dB of stopband rejection.

### First release

Generate regression cases across filter lengths,
band edges and weights. Publish the taps, integrated squared error, worst
transition gain and the effect of rounding. A maintainer can use those
cases to decide when to switch algorithms. Receiver dynamic range also
depends on the hardware and the arithmetic used to apply the filter.

## 4. Build a public library of scientific reference results

Give people with older gaming GPUs a way to contribute a small, independently
checkable calculation. A researcher could download the resulting table or
use a handful of difficult cases to test a new solver.

The scattering tables from direction 1 could be the first one. Each particle can be
computed independently. Later candidates include [atomic energies](../examples/helium.py),
reference values for special functions, and [closely spaced eigenvalues](../examples/tunnel.py).

### First release

1. Publish one versioned set of inputs, a fixed program and a result format.
   Include units, tolerances, solver settings, software versions, device
   information and failed cases.
2. Run overlapping subsets on different machines. Compare raw bits where
   [the numerical contract](accuracy.md) supports it and compare physical
   observables within stated tolerances elsewhere.
3. Check selected results with a different algorithm or higher precision.
   Two machines running the same code can reproduce the same mistake.
4. Release the data with a small verification script and a worked example
   that runs on a CPU. Track how much time and energy each verified case costs.

Start with files that contributors can run locally. A scheduling service
becomes worthwhile once a research group needs more cases than one machine
can reasonably produce and volunteers can verify each other's results.

## 5. Test a multiprecision backend for lattice physics

Lattice physicists use simulated measurements at different times to infer
how a system's response varies with energy. Repeating the reconstruction
across many target energies can involve solving the same difficult system
with many different right-hand sides.

[lsdensities](https://lupoa.github.io/lsdensities/Introduction.html)
has a synthetic example using 128 **decimal digits** and an ill-conditioned
linear system. For the exponential basis exp(−tE), integrating the product of
two basis functions over positive energies gives 1/(t+s). This is a shifted
Hilbert matrix, closely related to the example in the crtblas Python guide.

### First experiment

Reproduce the synthetic example with mpmath. For each fixed
positive definite regularized matrix, stack the right-hand sides for all
target energies and call `solve_spd` once. Start at 512 bits and repeat at
768 bits. Construct the matrix, right-hand sides and final sums with enough
precision as well. Compare the reconstructed spectrum with the known
synthetic answer and the mpmath result, then time the entire parameter scan.
The tutorial uses only 32 time points, which is far too small for a GPU.
This is only worth pursuing for somebody with several hundred of them.
Extra digits cannot remove uncertainty in the observed correlator.

## Ideas that did not work out

- **Ice crystals for microwave satellites:** at 183 to 664 GHz, `FP128` reaches
  plates that are 2 to 3 times wider than with `FP64`. But a
  [public database](https://doi.org/10.5281/zenodo.4646605) already has real
  hexagonal plates of these sizes. Compared with them, smooth crystals and flat
  cylinders of the same volume are typically 2 to 17 % off in extinction, and
  40 to 70 % in the light sent straight back. It is open how much of that is due
  to the database, whose larger plates differ by up to 8 % from what the smaller
  ones predict at 1 GHz.
- **Photonic crystals:** the matrix products of a
  [band gap calculation](https://github.com/hyoseokp/glass-photonic-band-gap)
  were up to 2.8 times faster on an RTX 4070 Ti SUPER than on the CPU. But the
  whole calculation took 2.91 s with crtblas and 2.27 s with a better CPU method.
- **Particle accelerators and power grids:** as far as we know, they need many
  tiny systems or sparse matrices, and crtblas is for large dense ones.

### Reusable integration weights for irregular directions

Imagine estimating the total power radiated by a simulated loudspeaker
from a fixed set of directions. A single high-precision solve could produce
weights reused at every frequency. This is a form of
[quadrature on the sphere](https://www.afit.edu/bios/publications/SphereRBFQuad_SAMFormat.pdf).

The synthetic test used 256 perturbed Fibonacci sphere points. For
unit directions x and y, the kernel was exp(−a(1−x·y)). Solving against a
vector of ones and normalizing the weights to sum to one gave a rule for
estimating the spherical mean. The test covered 500
random orientations of a smooth beam proportional to exp(6(x·y−1)), with
known spherical mean one.

| Method | RMS error in the spherical mean |
| --- | ---: |
| Equal weights | 0.010 |
| FP64 solve, a = 1 | 0.0000039 |
| FP128 solve, a = 1, weights saved in FP64 | 0.000000013 |
| FP64 solve, a = 2 | 0.000000013 |

Tuning the kernel matched the FP128 result here,
and negative weights can amplify measurement noise. A useful next test would
compare sensitivity to missing directions and noise against a local method.
The best use of high precision here may be to evaluate how much error comes
from the solver when comparing different sampling grids.
