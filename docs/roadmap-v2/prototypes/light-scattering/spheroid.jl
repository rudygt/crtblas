# A flat particle of ice: a spheroid with axis ratio 3, as in issue 28 of pytmatrix
#
#   julia -t 16 --project=<environment> spheroid.jl <GPU> <types> <size:order:points> ...
#
# Types, separated by commas: 64, 128, 320 and plain (FP128 without crtblas).
# The size is the radius of a sphere with the same volume. Lengths are in units of wavelength / 2 pi.

using TransitionMatrices, Quadmath, CrtBLAS, LinearAlgebra, Printf
const TM = TransitionMatrices
include("refine.jl")

function compute(F, size, order, points)
    c = F(size) / cbrt(F(9))
    index = Complex{F}(F(1311) / 1000)
    return transition_matrix(Spheroid{F, Complex{F}}(3c, c, index), 2 * F(π), order, points)
end

const products, on_gpu, one_by_one = Ref(0), Ref(0.0), ReentrantLock()

"Product on the GPU, with a count and a clock"
function timed_matmul(device, A, B)
    return lock(one_by_one) do
        products[] += 1
        start = time_ns()
        X = matmul(device, A, B)
        on_gpu[] += (time_ns() - start) / 1e9
        return X
    end
end

function measure(name, F, size, order, points)
    products[], on_gpu[] = 0, 0.0
    seconds = @elapsed T = compute(F, size, order, points)
    scattered, removed = calc_Csca(T), calc_Cext(T)
    # Light that comes from the side and continues in the same direction
    S = amplitude_matrix(T, F(π) / 2, F(0), F(π) / 2, F(0); λ = 2 * F(π))
    @printf("size %2d, order %2d, %-14s %6.2f s. Scattered: %-15.10g differs from removed light by %.0e. S_vv %.3f%+.3fi, S_hh %.3f%+.3fi\n",
        size, order, name, seconds, scattered, abs(removed - scattered) / abs(removed),
        real(S[1, 1]), imag(S[1, 1]), real(S[2, 2]), imag(S[2, 2]))
    products[] > 0 && @printf("    of it %.2f s for %d products on the GPU\n", on_gpu[], products[])
    flush(stdout)
end

setprecision(BigFloat, 320)
Device(ARGS[1]; accuracy = :fast) do device
    function product(L, R_re, R_im)
        n = size(R_re, 2)
        X = timed_matmul(device, transpose(L), [R_re R_im])
        return complex.(X[:, 1:n], X[:, (n + 1):(2n)])
    end
    solver(P, Q) = refined_solve((A, B) -> timed_matmul(device, A, B), P, Q)

    names = Dict("64" => ("FP64", Float64), "128" => ("FP128, crtblas", Float128),
        "320" => ("320 bits", BigFloat), "plain" => ("FP128", Float128))
    use_crtblas(type) = (TM.PRODUCT[], TM.SOLVER[]) = type == "128" ? (product, solver) : (nothing, nothing)
    types = split(ARGS[2], ",")
    for type in types # a small particle first, so that Julia compiles everything before the clock starts
        use_crtblas(type)
        compute(names[type][2], 2, 6, 24)
    end
    for text in ARGS[3:end], type in types
        use_crtblas(type)
        measure(names[type]..., parse.(Int, split(text, ":"))...)
    end
end
