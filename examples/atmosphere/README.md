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
