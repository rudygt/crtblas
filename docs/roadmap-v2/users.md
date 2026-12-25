# Programs that could use the library

Large projects write their own fast code for more digits, as [SDPB](library.md#more-digits-than-fp128) does. Small scientific programs usually can't. When FP64 is not enough, they fall back to slow loops. This page looks for such programs and tests whether `crtblas` would help them.

Nobody from these projects has been asked yet.

## Light scattering by small particles

[TransitionMatrices.jl](https://github.com/JuliaRemoteSensing/TransitionMatrices.jl) calculates how ice crystals, dust and other small particles scatter light or radar waves. It is open source, written in Julia and under active development. It supports `Float128`, but its GPU version only computes in FP32 and FP64.

### More digits are needed here

How much light cylinders of ice scatter. Lengths are in units of wavelength / 2π, and correct results are bold:

| Radius × height | FP64 | FP128 | 320 bits |
| --- | --- | --- | --- |
| 20 × 40 | **3527** | **3527** | **3527** |
| 10 × 60 | 1.3 × 10¹³ | **1861** | **1861** |
| 8 × 80 | 7.2 × 10²⁴ | 7.4 × 10⁸ | **2624** |
| 40 × 16 | 9.2 × 10¹⁶ | 44,365 | **5558** |

How the correct values are known: this ice absorbs nothing, so a particle has to scatter exactly as much light as it takes out of the beam. With 320 bits, the two values agree to 5 digits or more. For the last three particles, a finer calculation (order 72 instead of 60 or 64) changes the result by less than 0.03%.

### What the library changes

For FP32 and FP64, the package builds its matrices with fast matrix products. For FP128 there are none, so it uses loops. A [small patch](prototypes/light-scattering/transition-matrices.patch) lets `crtblas` do these products. Time for one particle in FP128, on a Ryzen 7 7800X3D and a GTX 1080:

| Radius × height | Package as it is | Products from `crtblas` | Linear systems improved as well |
| --- | --- | --- | --- |
| 20 × 40 | 5.9 s | 5.3 s | 2.3 s |
| 10 × 60 | 5.7 s | Not measured | 2.4 s |

The results stay as exact as before. Fast products alone don't help much, because the linear systems take about 70% of the time. `crtblas` has no solver, so the test uses [a simple one](library.md#linear-systems-in-fp128) that needs only its products.

To be fair, the package solves its systems one after another on one core, although they are independent. This is the time for all systems of one particle, best of three runs:

| Largest system | FP128 on one core, as in the package | FP128 on 8 cores | Simple solver on 8 cores, with products from the GTX 1080 |
| --- | --- | --- | --- |
| 120 unknowns | 3.9 s | 0.36 s | 0.13 s |
| 200 unknowns | Not measured | 2.5 s | 0.56 s |

So a large part of the gain comes from using all cores. The GPU helps more with larger particles. For systems as small as these, the [CPU backend](cpu.md) would be useful too.

### Limits

- **There is another way.** Another method of the package, invariant imbedding, needs only FP64, but it approaches the correct value slowly. For the last three particles, it was 0.3 to 1.1% away after 3 to 17 seconds, and one of its settings failed for the flat one. More digits are for those who need a more exact result than that.
- **Few users.** The package has 22 stars on GitHub (December 2026).
- **`accurate` mode refuses these products,** because numbers in the same row differ too much in size. The results above come from `fast` mode, the default of the Julia package. See [Gaps in FP128](library.md#gaps-in-fp128).

### Why this stays a test

The package could offer `crtblas` as an option only if the Julia package `CrtBLAS` were in Julia's registry too ([rules](https://github.com/JuliaRegistries/General#can-my-package-in-this-registry-depend-on-unregistered-packages)). For code written with AI tools, a person has to review and understand all of it before that ([rules](https://github.com/JuliaRegistries/General#is-there-any-policy-regarding-the-use-of-llms-in-registered-packages)). That takes more time than this project has, so `CrtBLAS` stays out of the registry. The plan is to help the same kind of program in Python instead.

## Light scattering in Python

[pytmatrix](https://github.com/jleinonen/pytmatrix) does this kind of calculation in Python and also has functions for weather radar. It has 130 stars on GitHub, and PyPI counts 624 downloads in the last month (December 2026). Its core is a Fortran program from NASA that computes in FP64. The last change is from May 2023.

Its users run into two problems:

- **Large or flat particles don't work.** A user reports that particles with an axis ratio of 3 stop at a size of about 18 ([issue 28](https://github.com/jleinonen/pytmatrix/issues/28)). The author wrote in 2020 that the best solution would be a new core in Python and NumPy, but that there was no time for it, and left the issue open for someone who wants to try ([issue 10](https://github.com/jleinonen/pytmatrix/issues/10#issuecomment-646163667)).
- **It is hard to install.** NumPy's tools for Fortran are gone since Python 3.12 ([issue 32](https://github.com/jleinonen/pytmatrix/issues/32)).

[rustmatrix](https://github.com/swnesbitt/rustmatrix) solves the second problem. It is a translation of pytmatrix to Rust from 2026 and is still being worked on. But it computes in FP64 as well, and a test shows that it stops at about the same size.

More digits are a known remedy. NASA also offers its [Fortran programs](https://www.giss.nasa.gov/staff/mmishchenko/tmatrix/) in FP128, and says that these are 5 to 8 times slower and reach particles 2 to 3 times as large. pytmatrix and rustmatrix don't include them.

### FP128 doubles the size

How much light a flat particle of ice scatters. It is a spheroid with an axis ratio of 3, as in issue 28. Its size is the radius of a sphere with the same volume. All lengths are in units of wavelength / 2π, and correct results are bold:

| Size | rustmatrix 2.3.0 | FP64 | FP128 |
| --- | --- | --- | --- |
| 10 | Works | **1205.7** | **1205.7** |
| 20 | Stops with an error | **3315.0** | **3315.7** |
| 30 | Stops with an error | 7426 | **8045.1** |
| 40 | Stops with an error | 28,557 | **13,336.4** |

The values for FP64 and FP128 come from TransitionMatrices.jl. In FP64, a finer calculation (a higher order) can make the result worse, so 7 or 8 orders were tried for each size from 20 on, and the table shows the best one. rustmatrix works up to size 18, and at sizes 10, 15 and 18 it agrees with TransitionMatrices.jl to 0.4% or better.

How the correct values are known: this ice absorbs nothing, so a particle has to scatter exactly as much light as it takes out of the beam. In FP128, the two values agree to 7 digits or more. This was also used to choose the best order in FP64, where they differ by 3% for size 30 and by 100% for size 40. A calculation with 320 bits confirms the value for size 40, which is about the limit of FP128.

For the largest particle, FP128 takes 18 seconds, and 8 with `crtblas` and a GTX 1080.

### How fast it is

NASA's FP128 program needs no GPU. It was built with GCC's Fortran compiler and compared on the particle of size 30, with the same order and the same number of points for all. Every program gives the same result to 10 digits. Time for each particle, on a Ryzen 7 7800X3D with 8 cores. For 16 at once, it is the total time divided by 16:

| | One alone | 16 at once |
| --- | --- | --- |
| NASA's program | 15 s, on one core | 1.21 s |
| TransitionMatrices.jl | 5.3 s | 1.03 s |
| With `crtblas` and a GTX 1080 | 1.9 s | 0.36 s |
| With `crtblas` and an RTX 4070 Ti SUPER | 2.0 s | 0.27 s |

- **Without a GPU, NASA's FP128 program is already a good answer.** It works up to size 38, while its FP64 version already stops with an error at size 20. It also finds the right order on its own, which takes a third longer than in the table. At size 40 this search fails, and the best result with a fixed order is 0.1% off.
- **With a GPU, `crtblas` is about 3 to 4.5 times faster** than NASA's program on all cores. At size 38, the RTX 4070 Ti SUPER needs 0.62 seconds for each particle, and NASA's program 2.84.
- **The CPU is the limit, not the GPU.** Of the 2 seconds for one particle, the GPUs work for less than half a second. With 16 at once, the RTX 4070 Ti SUPER is still only about half busy. So a new program should prepare its matrices with as little work on the CPU as possible.

### The plan

1. **Publish the [solver](library.md#linear-systems-in-fp128)** with the next version of the Python package. It is finished and waits in [pull request #22](https://github.com/rudygt/crtblas/pull/22).
2. **Write a small program in Python** that calculates spheroids and cylinders in FP128, with products and linear systems from `crtblas`. It should take the same inputs as pytmatrix, so that people can use it without learning anything new. The tables above, rustmatrix and NASA's program are there to check it.
3. **Then show it** to the people in issues 10 and 28, and to the author of rustmatrix. That program could switch to FP128 for particles that don't work in FP64. For people without a GPU, mention NASA's FP128 program as well.

## How many programs are there?

Julia's package registry gives an idea, because it lists the dependencies of every package. Optional ones are included here (December 2026):

| Packages | Number |
| --- | --- |
| In the registry | 15,106 |
| That use a number type with more digits than FP64 (Quadmath, DoubleFloats, MultiFloats, Arblib or ArbNumerics) | 77 |
| Of these, that also use linear algebra for such types (GenericLinearAlgebra or GenericSchur) | 14 |

Two of them look suitable. Neither was tested:

| Package | Purpose | More digits through | What would help |
| --- | --- | --- | --- |
| [Loraine.jl](https://github.com/kocvara/Loraine.jl) | Semidefinite optimization | MultiFloats | FP128 products and a solver. The Julia package of `crtblas` already accepts these numbers |
| [ClusteredLowRankSolver.jl](https://github.com/nanleij/ClusteredLowRankSolver.jl) | Semidefinite optimization | Arblib, with any number of digits | [Products with more digits than FP128](library.md#more-digits-than-fp128). A comment in its code says that less precise matrix products make it faster |

Python has no such list. But NumPy has an FP128 type, [numpy-quaddtype](https://github.com/numpy/numpy-quaddtype), and the Python package of `crtblas` uses it too. NumPy's own linear algebra refuses this type. In February 2026, a maintainer of SciPy wrote there that a quad precision linear solver "would be very helpful" ([comment](https://github.com/numpy/numpy-quaddtype/issues/68#issuecomment-3850384267)). The answer was that NumPy itself needs a big change first. So this is a good place to show the [solver](library.md#linear-systems-in-fp128) once it is published.

## Checked, but not a match

| Program | Purpose | Why not |
| --- | --- | --- |
| [Optiland](https://github.com/optiland/optiland), [DeepLens](https://github.com/vccimaging/DeepLens), [ray-optics](https://github.com/mjhoptics/ray-optics) | Lens design | They follow single rays of light and multiply only small matrices |
| [Chromatix](https://github.com/chromatix-team/chromatix) | Wave optics | Only small matrices |
| [prysm](https://github.com/brandondube/prysm) | Wave optics | It has large FP64 products, and `crtblas` runs them without changes. But a GTX 1080 is at best as fast as the 8-core CPU: 169 against 171 ms for 2048 points in the pupil and 1024 in the focal plane, and 7.8 against 2.0 ms for 512 and 256 |
| [grcwa](https://github.com/weiliangjinca/grcwa) | Flat lenses (metasurfaces) | Matrix products take 23 to 27% of the time. Eigenvalues take 61 to 66%, on a CPU with FP64 |
| SPECTRA-RCWA ([arXiv 2611.30305](https://arxiv.org/abs/2611.30305)) | Flat lenses (metasurfaces) | It needs nothing but matrix products, but FP32 is enough: the authors report that FP64 changes the results by 3 × 10⁻⁶ at most |
