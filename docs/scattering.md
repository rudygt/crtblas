# Light scattering by small particles

[examples/scattering.py](../examples/scattering.py) calculates how spheroids and cylinders scatter light or radar waves. These shapes stand for small particles in the air, such as ice crystals and dust.

The program uses the T-matrix method, which loses many digits for large particles that are flat or long. In `FP64`, the result is then wrong or there is none. Here, the critical part is computed in `FP128` on the GPU, so flat and long particles can be more than twice as large.

The [atmospheric scattering database](../examples/atmosphere/README.md) compares 54 synthetic dust cases with an independent solver and measures how omitting failed cases changes mean extinction. You can query the tables without a GPU.

## How to use it

Install the package with `pip install crtblas` (version 0.3.0 or newer), and copy the file `scattering.py` into your project:

```python
import math

from scattering import Scatterer

ice = Scatterer(radius=15.0, wavelength=math.pi, m=1.311, axis_ratio=3)  # a flat crystal of ice

ice.set_geometry((90.0, 90.0, 0.0, 180.0, 0.0, 0.0))  # thet0, thet, phi0, phi, alpha, beta
S, Z = ice.get_SZ()  # amplitude matrix and phase matrix
extinction, scattering = ice.random_cross_sections()  # averages over all orientations
Z = ice.random_phase_matrices([5, 90, 175])  # the same for the phase matrix, for these scattering angles
```

Names, units, angles and signs are those of [pytmatrix](https://github.com/jleinonen/pytmatrix):

| Setting | Default | Meaning |
| --- | --- | --- |
| `radius`, `wavelength` | 1, 1 | Any unit of length, but the same for both |
| `radius_type` | `RADIUS_EQUAL_VOLUME` | `radius` belongs to the sphere with the same volume. With `RADIUS_EQUAL_AREA`, it is the one with the same surface. With `RADIUS_MAXIMUM`, `radius` is half of the width or height, whichever is larger |
| `m` | 2 | Complex refractive index. Its imaginary part is positive if the particle absorbs light |
| `axis_ratio` | 1 | Width divided by height, so flat particles have more than 1 |
| `shape` | `SHAPE_SPHEROID` | Or `SHAPE_CYLINDER` |
| `thet0`, `phi0`, `thet`, `phi` | 90, 0, 90, 180 | Directions of the incident and the scattered light, in degrees |
| `alpha`, `beta` | 0, 0 | Orientation of the particle, in degrees |
| `ddelt` | 0.001 | Wanted accuracy, see [below](#accuracy) |

- **Averages over orientations and sizes:** functions written for pytmatrix also accept a `Scatterer` of this program. This was tested with the modules `scatter`, `radar`, `orientation` and `psd` of [rustmatrix](https://pypi.org/project/rustmatrix/) 2.3.0.
- **Cross sections:** `cross_sections(h_pol=True)` gives extinction and scattering for the current orientation, `random_cross_sections()` the averages over all orientations. Extinction is all light that the particle takes out of the beam, scattered or absorbed.
- **Phase matrix for all orientations:** `random_phase_matrices(angles)` gives one matrix for each angle between the incident and the scattered light. The average is exact except for the error of the T-matrix, and takes less time than the T-matrix itself. For three dust particles, it agrees with [scatrs](https://usask-arg.github.io/scatrs/) to 3 × 10⁻⁵ or better.
- **Differences from pytmatrix:** `or_pdf` has no default, the old names of settings such as `eps` give an error, and there are no Chebyshev particles.
- **Which GPU:** by default the best one, or the one in the environment variable `CRTBLAS_DEVICE`. To choose in the program, pass an open device: `Scatterer(gpu, radius=...)`.

The slow part is the T-matrix. It is kept until you change the particle, so other directions and orientations take only a few milliseconds.

## Accuracy

The program increases the order of the T-matrix until its error is below `ddelt`. It doesn't know the true error, but it knows that the matrix must be symmetric, and how much the matrix and the cross sections still change with the order. The largest of these is `ice.tmatrix.error`.

- **It is an estimate, not a guarantee.** For 641 random spheroids, the true error was at most 0.4 times the estimate. For cylinders, the error falls only slowly with the order, because of their edges, and it was up to 3 times `ddelt` in about 45 random cases. Cylinders with the refractive index of a metal can be worse: with 0.2 + 3.4i, one result was 3 % off, and the estimate was 0.7 %.
- **It doesn't check the number of integration points.** There are enough of them for axis ratios from 0.05 to 20. For even longer or flatter particles, set `ndgs=4`, which uses almost twice as many.
- **It is relative to the whole matrix.** In directions with little light, the relative error is larger.
- **You get an error instead of a wrong result** if `FP128` is not enough: `ArithmeticError: FP128 is not enough: the smallest error is 3e-03, at order 83`. This was ice with an axis ratio of 3 and a size of 42, for which `ddelt=0.01` still works.

The results were compared with other programs:

- **NASA's program in `FP128`,** `amplq.lp.f`: 11 flat, long and round spheroids and cylinders, some of which absorb light. Extinction and scattering agree to 2 × 10⁻⁷ or better for spheroids. For cylinders, `ddelt` was 0.001, and they agree to about 10⁻⁴.
- **Mie theory** for spheres with sizes from 10⁻⁵ to 100: they agree to 5 × 10⁻⁷ or better.
- **rustmatrix** for 300 random particles that are easy for `FP64`: the amplitude matrices of spheroids agree to 5 × 10⁻⁶ or better.

## Which particles need FP128

Largest size for which the program finds an error below 0.001, for ice (refractive index 1.311). The size is 2π · `radius` / `wavelength`, where `radius` belongs to the sphere with the same volume. For the `FP64` column, the same program computed everything in `FP64`:

| Shape | Axis ratio | `FP64` | `FP128` |
| --- | --- | --- | --- |
| Flat spheroid | 3 | 15 | **40** |
| | 5 | 8 | **20** |
| | 10 | 4 | **10** |
| Long spheroid | 1/3 | 12 | **29** |
| | 1/5 | 5.5 | **12** |
| | 1/10 | 2 | **5** |
| Flat cylinder | 3 | 9 | **20** |
| Long cylinder | 1/3 | 6.6 | **14** |
| Cylinder as wide as high | 1 | 36 | **60 or more** |

- **Round particles rarely need more digits.** This is also true for raindrops in the beam of a weather radar: `FP64` works up to a size of 17 or more, and the largest drops have a size of about 8.
- **Other `FP64` programs** can have a lower limit. rustmatrix reaches size 18 for an axis ratio of 3, and stops with an error above that.

## Speed

Time for one T-matrix with `ddelt=0.001`, including the search for the order. "CPU" is the same program with the `FP128` products of NumPy (numpy-quaddtype) instead of a GPU:

| Particle | Size | GTX 1080 | CPU (Ryzen 7 7800X3D) |
| --- | --- | --- | --- |
| Flat ice, axis ratio 3 | 10 | 0.09 s | 0.14 s |
| | 30 | 0.4 s | 0.95 s |
| | 40 | 0.7 s | 1.9 s |
| Water in microwaves (7.99 + 2.21i), axis ratio 2 | 8 | 0.7 s | |
| | 12 | 4.5 s | |

NASA's program in `FP128` needs 20 s on one CPU core for the flat ice of size 30. For many particles at once, the difference is smaller: 0.2 s for each with two processes and the GTX 1080, and 1.2 to 1.6 s with 16 processes of NASA's program, there without its search for the order.

- **Much slower on Windows:** the results are the same, but the flat ice of size 30 takes 16.5 s there with an RTX 4070 Ti SUPER. The GPU is not the reason, but the `FP128` arithmetic of NumPy, which is [very slow on Windows](python.md#fp128-arithmetic-on-windows). With a faster build of the package that does it, numpy-quaddtype, the same crystal takes 0.53 s.
- **Several processes:** set the environment variable `OPENBLAS_NUM_THREADS=1`. Otherwise their threads block each other, and they can be 50 times slower.
- **Integrals over all directions:** functions such as `sca_xsect` and `asym` of pytmatrix calculate thousands of directions, which takes 10 seconds or more for each particle. For the scattering cross section, `cross_sections()` needs about a millisecond.

## How it works

The formulas are those of [Somerville, Auguié and Le Ru (2011)](https://doi.org/10.1364/OL.36.003482), which avoid the worst loss of digits. On top of that:

- **Integrals in `FP128`:** they are matrix products of functions at the points of integration, so `crtblas.matmul` computes them.
- **A power of two for each point:** `crtblas` keeps 120 bits below the largest number of a row, but the functions vary more than that. So each point gets a power of two that is multiplied into one factor and divided out of the other. This changes no digit of the product.
- **Few points:** 2 for each order and 16 more are enough for axis ratios from 0.05 to 20, because the points are not spaced evenly in the cosine of the angle, but closer together where the surface is strongly curved.
- **Linear systems in `FP64` where possible:** once the integrals are exact, `FP64` is enough for most particles. For the others, such as large particles that absorb much light, the program uses `crtblas.solve`.

## Other programs

- **[NASA's T-matrix programs](https://www.giss.nasa.gov/staff/mmishchenko/tmatrix/)** in Fortran also exist in `FP128`. They need no GPU, and were used to check this one. pytmatrix is based on their `FP64` version.
- **[TransitionMatrices.jl](https://github.com/JuliaRemoteSensing/TransitionMatrices.jl)** in Julia calculates many more shapes, with any number of digits. For spheroids, its option `stable = true` needs only `FP64`. For an axis ratio of 3 it reaches size 31, and for very flat ones it even gets further than this program: with a ratio of 10, it works at size 20.
