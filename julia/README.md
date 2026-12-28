# CrtBLAS.jl (experimental)

`CrtBLAS` multiplies matrices and computes symmetric eigendecompositions in FP128 (IEEE binary128,
about 34 digits) on the GPU, using ordinary Julia arrays. It also offers FP64 products. FP128 numbers are
`Float128` from [Quadmath.jl](https://github.com/JuliaMath/Quadmath.jl). The interface may still change
before 1.0.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/rudygt/crtblas", subdir = "julia")
Pkg.add("Quadmath")     # the Float128 type
```

This downloads a prebuilt library for Linux or Windows on x86-64, so no compiler is needed. It requires
Julia 1.10 or later and a GPU driver with Vulkan 1.3. On Linux, also install the Vulkan loader if it is
missing (`libvulkan1` on Debian and Ubuntu).

To use your own build of the library, set the environment variable `CRTBLAS_LIBRARY` to the path of
`libcrtblas_eigh.so`, which `make build/libcrtblas_eigh.so` creates.

## Quick start

This is [examples/quickstart.jl](https://github.com/rudygt/crtblas/blob/main/julia/examples/quickstart.jl):

```julia
using CrtBLAS, LinearAlgebra, Quadmath

# The 16 x 16 Hilbert matrix, computed in FP128 from the start.
n = 16
A = [1 / Float128(i + j - 1) for i in 1:n, j in 1:n]

values, residual = Device() do gpu
    println("Device: ", gpu.info.name)
    values, vectors = eigh(gpu, A)
    values, maximum(abs, matmul(gpu, A, vectors) - vectors * Diagonal(values))
end

println("smallest eigenvalue, FP128: ", values[1])
println("smallest eigenvalue, FP64:  ", eigmin(Symmetric(Float64.(A))))

# The product of the eigenvalues is the determinant, which is exactly 1 / (a known integer).
inverse_det = prod(factorial(big(k)) for k in 0:2n-1) ÷ prod(factorial(big(k)) for k in 0:n-1)^4
relative_error = Float64(abs(prod(values) * Float128(inverse_det) - 1))
println("determinant, relative error: ", relative_error)
@assert relative_error < 1e-9 && residual < 1e-32
```

## `Device`

```julia
Device("4070") do gpu
    C = matmul(gpu, A, B)
end
```

`Device(spec = nothing; accuracy = :fast)` opens one GPU. `spec` is a device index (from 0) or part of its
name; by default the `CRTBLAS_DEVICE` environment variable or the best available GPU is used.
`list_devices()` shows what is available. Without the `gpu` argument, the functions below use one shared
default device.

- **`matmul(gpu, A, B)`**: product of two matrices. The result is `Float128` if either input is `Float128`,
  `ComplexF64` if either input is complex (`Float64`/`Float32`), otherwise `Float64`. Transposes, adjoints
  (conjugate transpose for complex matrices), views, `Symmetric` and any other `AbstractMatrix` work.
- **`matmul!(gpu, C, A, B, α = true, β = false)`**: stores `α * A * B + β * C` in `C`, like
  `LinearAlgebra.mul!`.
- **`upload(gpu, A)` / `DeviceMatrix{T}(undef, gpu, m, n)` / `download(dA)`**: keep `Float64` or
  `Float128` matrices in GPU memory across repeated `matmul` / `matmul!` calls to avoid PCIe transfers.
  `transpose(dA)` and `dA'` are zero-copy views, `upload!(dA, A)` overwrites in place (it refuses to
  round `Float128` data to `Float64`), and `Array(dA)` is
  an alias for `download(dA)`. For `matmul!` with `DeviceMatrix{Float128}`, `(α, β)` must be `(1, 0)`,
  `(-1, 0)`, `(0, 0)` or `(0, 1)`. If `matmul!` throws a `CrtblasError`, the contents of a `DeviceMatrix`
  `C` are undefined.
- **`eigh(gpu, A)`**: all eigenvalues (ascending) and eigenvectors of a real symmetric matrix, in FP128, as
  a `LinearAlgebra.Eigen`. `A` must be exactly symmetric; `Symmetric(A)` uses only the upper triangle and
  `Symmetric(A, :L)` only the lower one. Errors are about 1e-34 times the largest eigenvalue, so
  eigenvalues much smaller than that have fewer correct digits.
- **`close(gpu)`**: frees the GPU memory (including any open `DeviceMatrix` buffers belonging to it).
  Leaving the `do` block does this.

`accuracy = :fast` is accurate relative to the largest entries of each row of `A` and column of `B`.
`:accurate` throws an error if those entries differ so much in size that a result could lose many
digits. `:strict` throws one if any input digit would be lost.

`A * B`, `mul!` and `eigen` are unchanged and still run on the CPU.

## Element types

- Write decimal constants as `parse(Float128, "0.1")`. The literal `0.1` is already rounded to FP64.
- `Float128.(A)` converts FP64 values exactly. It cannot bring back digits that were already lost, so
  compute the matrix entries in FP128 from the start.
- `Float64x2` from [MultiFloats.jl](https://github.com/dzhang314/MultiFloats.jl) also works, and gives
  `Float64x2` results. The GPU computes in FP128, so the conversion keeps at least 107 bits of each result,
  but results outside the FP64 range become infinite or lose digits. Inputs are rounded to 113 bits, which
  matters only if there is a gap between the two parts of a number.
- `ComplexF64` (and `ComplexF32`, promoted to `ComplexF64`) works in `matmul` and `matmul!` via
  `crtblas_zgemm`. `ComplexF128`, `BigFloat`, and longer `MultiFloat` matrices throw an `ArgumentError`.

## Speed

RTX 4070 Ti SUPER against Julia's own `A * B` on one thread of a Ryzen 7 7800X3D (Julia 1.13.5, Windows).
Times include copying the matrices to the GPU and back. The `Float128` products use `matmul!`, which reuses
the result matrix:

| `N` | `Float128`, CPU | `Float128`, GPU | `Float64x2`, CPU | `Float64x2`, GPU |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 123 ms | **0.14 ms** | **1.5 ms** | 2.2 ms |
| 256 | 827 ms | **0.33 ms** | 11.9 ms | **8.0 ms** |
| 512 | 6650 ms | **1.1 ms** | 104 ms | **40 ms** |
| 1024 | - | **3.4 ms** | 804 ms | **126 ms** |
| 2048 | - | **14 ms** | - | - |
| 4096 | - | **64 ms** | - | - |

- **`Float128`** gains the most, because CPUs compute it in software.
- **`Float64x2`** is much faster on the CPU, and most of its GPU time is spent converting on one CPU thread.
  A multithreaded CPU product may well be faster than the GPU here.
- **`eigh`** takes 0.06 s for `N = 512`, 0.22 s for 1024 and 0.92 s for 2048.
- The first product after a pause can take up to 0.2 s, while the GPU wakes up.

## Errors and limits

`CrtblasError` means the GPU could not do the computation: NaN or infinity in the input, a matrix too
large for the device, or inputs refused by the accuracy mode. There is no silent fallback to the CPU.

- Products of Julia arrays that are too large for the GPU are computed in blocks, with the same result.
  Products of `DeviceMatrix` values and `eigh` are not: GPU memory and the driver's buffer limits apply
  to them. The inner dimension of a product is limited to 131071.
- Calls from several threads are safe and run one after another. A call blocks its thread; use
  `Threads.@spawn` to do other work in the meantime.
- Ctrl-C takes effect when the running product ends. In `eigh`, which starts with an FP64
  eigendecomposition on the CPU, it takes effect at the end of that step or of the whole computation.

## Development

```sh
make check-julia     # also part of `make check`; compiles the library and uses Mesa's CPU Vulkan driver
```

To use the libraries of a new release, run `packaging/julia_artifacts.jl` and follow the steps in it.
