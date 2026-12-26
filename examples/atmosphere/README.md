# Atmospheric scattering database

What happens to mean extinction when a scattering code drops the particles
it cannot solve? This pilot covers 54 synthetic dust cases. It includes
orientation-averaged extinction and scattering cross sections, solver
diagnostics and independent calculations for every case.

**The FP64 version of our example failed on four flat particles.** Both
mixed-precision runs returned all 54 results. On the tighter run, the
largest relative difference from the independent calculation was
1.42 × 10⁻⁸ or less across both cross sections.

## Explore the data

Run these commands from the repository root. Reading the tables and
creating the database require only Python 3 with SQLite.

```sh
python3 -m examples.atmosphere.database
python3 -m examples.atmosphere.database --output atmosphere.sqlite
python3 -m unittest discover -s tests -p test_atmosphere.py
```

The first command prints a summary. The second saves a new SQLite file
for use in a database browser. The four tab-separated files below contain
the source data. The SQLite file can be rebuilt from them at any time.

| Table | Calculation | Met target | Above target | Failed |
| --- | --- | ---: | ---: | ---: |
| [fp64](fp64.tsv) | NumPy FP64, target 10⁻³, ndgs 2 | 48 | 2 | 4 |
| [mixed](mixed.tsv) | crtblas, target 10⁻³, ndgs 2 | 51 | 3 | 0 |
| [tight](tight.tsv) | crtblas, target 10⁻⁵, ndgs 4 | 50 | 4 | 0 |
| [reference](reference.tsv) | Independent solver, 54 results | — | — | 0 |

For example, find the cases missing from the FP64 table and see how closely
the tight run agrees with the independent solver.

```sql
SELECT wavelength_nm, radius_nm, axis_ratio,
       t.extinction_nm2, t.extinction_rel_error, t.scattering_rel_error
FROM comparison AS t JOIN result AS f USING (wavelength_nm, radius_nm, axis_ratio)
WHERE t.method = 'tight' AND f.method = 'fp64' AND f.status = 'failed'
ORDER BY wavelength_nm, radius_nm;
```

## How much changes when a size is missing?

Each shape has the same illustrative distribution of equal-volume radii.
The refractive index is fixed at 1.53 + 0.003i at all wavelengths. The
shape parameter is width divided by height, with 0.5 for long spheroids,
1 for spheres and 3 for flat spheroids. Each shape is analyzed separately.

| Radius (nm) | 100 | 250 | 500 | 800 | 1000 | 1300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Particles per 100 | 20 | 30 | 25 | 15 | 7 | 3 |

The table shows only flat spheroids. The other shapes had no failed cases.

| Wavelength | Failed radii (nm) | Particles lost | Extinction lost | Change in mean after renormalizing |
| --- | --- | ---: | ---: | ---: |
| 355 nm | 800, 1000, 1300 | 25% | 67.74% | −56.99% |
| 532 nm | 1300 | 3% | 15.05% | −12.42% |
| 1064 nm | None | 0% | 0% | 0% |

The `omission` view uses the **same reference cross sections** for both
averages to isolate the effect of dropping sizes. For each method, it
removes only the rows marked `failed`. At 355 nm, the 75 remaining
particles account for 32.26% of the original extinction. Dividing by 0.75
gives a mean cross section about 43% of the original mean.

```sql
SELECT wavelength_nm, missing_fraction, missing_extinction_fraction,
       full_mean_nm2, retained_mean_nm2
FROM omission
WHERE method = 'fp64' AND axis_ratio = 3
ORDER BY wavelength_nm;
```

These percentages depend on the chosen particle counts, shapes and optical
constants. They describe a numerical experiment. Applying this to a real
dust plume would require measured inputs. The experiment does not test
backscatter, depolarization, or other FP64 algorithms.

## Reading the diagnostics

- `particle` stores the grid, refractive index and number fractions.
  `settings` stores the T-matrix tolerance and integration density.
- `result` stores cross sections in nm², averaged over random orientations.
  Divide by π times the squared equal-volume radius for dimensionless
  efficiencies. In the TSV files, `NA` denotes a failed cross section
  and blank fields denote unavailable diagnostics. Both map to SQL NULL.
- The [local solver](../../docs/scattering.md) uses FP128 for critical
  integrals and selected solves in both mixed runs. Its error estimate
  concerns the T-matrix as a whole. It can return a final estimate up
  to three times the requested tolerance. Those above the target are
  marked `above_target`. An exception from the convergence check gives
  `failed` and the best available diagnostics. Other exceptions stop the run.
- For local results, `order_n` is the expansion order and `points` counts
  integration nodes on the upper half of the particle. For the independent
  spheroid solver they are its reported `n_terms` and `n_theta`. Error
  estimates have different definitions across solvers.
- The independent run used [scatrs](https://usask-arg.github.io/scatrs/api.html)
  with Mie theory for the 18 spheres and its orientation-averaged T-matrix
  method for 36 nonspherical cases (automatic precision, relative tolerance
  10⁻⁸). Both use the equal-volume size parameter 2πr/λ. The `comparison`
  view reports absolute relative differences from those calculations.
  Agreement provides a cross-check. The true errors may differ.

## Recompute the grid

The checked-in calculations used Python 3.12.10, NumPy 2.5.5, crtblas 0.3.1,
scatrs 0.3.0 and two OpenBLAS threads. The mixed runs used Mesa llvmpipe
(LLVM 20.1.2) with `CRTBLAS_ALLOW_SOFT_DP4A=1`. No GPU timings were taken.
On a supported Vulkan GPU, leave that variable unset.

With those packages installed, generate fresh tables in a separate directory.
Each command starts a new process because the FP64 comparison changes the
example's module-level arithmetic type. Device information and convergence
messages go to standard error.

```sh
export OPENBLAS_NUM_THREADS=2
mkdir -p build/atmosphere
for method in fp64 mixed tight reference; do
    python3 -m examples.atmosphere.generate "$method" > "build/atmosphere/$method.tsv" || exit 1
done
python3 -m examples.atmosphere.database --directory build/atmosphere
```

The grid and weights are in [generate.py](generate.py). Keep all four
tables from the same configuration together. The loader rejects partial
grids, duplicate keys and invalid cross sections.

## Comparison with measured feldspar dust

[feldspar.py](feldspar.py) computes how brightness and polarization change with the angle, for 11 shapes and 96 sizes of dust, and compares them with laboratory measurements of feldspar in red light (632.8 nm). The measurements by [Volten et al. (2001)](https://doi.org/10.1029/2001JD900068) are from the [Granada-Amsterdam light scattering database](https://scattering.iaa.es/en/node/153), which asks to cite them and Muñoz et al., JQSRT 331, 109252 (2025). They are not part of this repository.

Root mean square difference to the measured curves, for brightness (F11, relative to 30°) in powers of ten:

| Shapes | log F11 | F12 / F11 | F22 / F11 | F33 / F11 | F34 / F11 | F44 / F11 |
| --- | --- | --- | --- | --- | --- | --- |
| Spheres | 0.275 | 0.299 | 0.356 | 0.298 | 0.165 | 0.140 |
| Flat, axis ratio 3 | 0.076 | 0.033 | 0.087 | 0.079 | 0.099 | 0.092 |
| Equal mixture of 10 shapes, no spheres | 0.132 | 0.141 | 0.115 | 0.133 | 0.117 | 0.106 |
| Fitted mixture | 0.035 | 0.074 | 0.030 | 0.020 | 0.045 | 0.023 |

- **The fitted mixture is mostly made of the shapes that need `FP128`:** half of the surface has an axis ratio of 3, a quarter 1/3, and 17 % 1/2. The fit has 10 free weights, so it shows that such a mixture can describe the measurements, not that the grains have these shapes.
- **`FP64` loses large grains:** it covers 79 % of the surface of the dust for an axis ratio of 3 and 68 % for 1/3, and `FP128` covers 97 % and 93 %. If the failed sizes are left out, the brightness at 5° relative to 30° falls by 22 % and 36 %, and by 9 % for the equal mixture. It was measured to 0.7 %.
- **Digits are not the largest uncertainty at all angles:** the refractive index is only known to be between 1.5 and 1.6. For axis ratios of 3, 1/2 and 1/3, these limits change the brightness by up to 26 % at some angles, but by 8 % or less at 5°. For the other five curves, the effects of the index and of the failed sizes are similar for the ratios 3 and 1/3.
- **After a new fit, the difference is small:** without the failed sizes, the fitted mixture is only slightly worse (0.042 instead of 0.035 for log F11, and 0.037 instead of 0.023 for F44).

The computed curves used a refractive index of 1.55 + 0.001i and `ddelt=0.001`. `python -m examples.atmosphere.feldspar` lists the commands. In the database, F34 has the opposite sign to the one of `scattering.py`, which its measurements of water droplets confirm.
