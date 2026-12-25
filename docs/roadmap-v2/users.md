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

### What it would take

1. **Register the Julia package `CrtBLAS`.** Registered packages can't depend on unregistered ones ([rules](https://github.com/JuliaRegistries/General#can-my-package-in-this-registry-depend-on-unregistered-packages)). There are also [rules for code written with AI tools](https://github.com/JuliaRegistries/General#is-there-any-policy-regarding-the-use-of-llms-in-registered-packages): the README has to mention it, and a person has to review and understand all of the code.
2. **Add the solver** to the library or to the Julia package.
3. **Ask the author** whether an optional extension for `crtblas` would be welcome. The package already has one for `Quadmath`.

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

[numpy-quaddtype](library.md#gaps-in-fp128) is the way to reach programs in Python.

## Checked, but not a match

| Program | Purpose | Why not |
| --- | --- | --- |
| [Optiland](https://github.com/optiland/optiland), [DeepLens](https://github.com/vccimaging/DeepLens), [ray-optics](https://github.com/mjhoptics/ray-optics) | Lens design | They follow single rays of light and multiply only small matrices |
| [Chromatix](https://github.com/chromatix-team/chromatix) | Wave optics | Only small matrices |
| [prysm](https://github.com/brandondube/prysm) | Wave optics | It has large FP64 products, and `crtblas` runs them without changes. But a GTX 1080 is at best as fast as the 8-core CPU: 169 against 171 ms for 2048 points in the pupil and 1024 in the focal plane, and 7.8 against 2.0 ms for 512 and 256 |
| [grcwa](https://github.com/weiliangjinca/grcwa) | Flat lenses (metasurfaces) | Matrix products take 23 to 27% of the time. Eigenvalues take 61 to 66%, on a CPU with FP64 |
| SPECTRA-RCWA ([arXiv 2611.30305](https://arxiv.org/abs/2611.30305)) | Flat lenses (metasurfaces) | It needs nothing but matrix products, but FP32 is enough: the authors report that FP64 changes the results by 3 × 10⁻⁶ at most |
