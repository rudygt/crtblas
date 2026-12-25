# How much light does a cylinder of ice scatter? TransitionMatrices.jl in FP64, in FP128, and with crtblas.
#
#   julia -t 16 --project=<environment> particle.jl <device> <radius> <height> <order> <points> [variants]
#
# Lengths are in units of wavelength / 2π. The variants, separated by commas:
#   reference   numbers with 320 bits
#   fp64        the package as it is, in FP64
#   fp128       the package as it is, in FP128
#   accurate    matrix products from crtblas in its accurate mode
#   fast        matrix products from crtblas in its fast mode
#   solver      the same, and the linear systems with refine.jl
using TransitionMatrices, Quadmath, CrtBLAS, LinearAlgebra, Printf
const TM = TransitionMatrices
include("refine.jl")

const radius, height = parse.(Float64, ARGS[2:3])
const order, points = parse.(Int, ARGS[4:5])
const variants = split(get(ARGS, 6, "reference,fp64,fp128,accurate,fast,solver"), ",")
const calls, seconds = Ref(0), Ref(0.0)

function multiply(device, A, B)
    calls[] += 1
    seconds[] += @elapsed X = matmul(device, A, B)
    return X
end

function compute(F, radius, height, order, points)
    index = Complex{F}(F(1311) / 1000) # ice, without absorption
    return transition_matrix(Cylinder{F, Complex{F}}(F(radius), F(height), index), 2 * F(π), order, points)
end

# Error of the scattered light, and largest error of all matrices
error_of(x, y) = Float64(abs(x - oftype(x, y)) / abs(oftype(x, y)))
error_of(X::Matrix{C}, Y::Matrix) where {C} = Float64(norm(X - C.(Y)) / norm(C.(Y)))

function measure(name, F, reference)
    compute(F, 1, 2, 6, 24) # compiles everything
    TM.SOLVE_NS[] = calls[] = steps[] = slow[] = 0
    seconds[] = 0.0
    time = @elapsed T = compute(F, radius, height, order, points)
    scattered, removed = calc_Csca(T), calc_Cext(T)
    @printf("%-9s %6.2f s, of it linear systems %5.2f s. Scattered: %.14g", name, time, TM.SOLVE_NS[] * 1e-9, scattered)
    if reference !== nothing
        @printf(" (error %.1e, largest error of a matrix %.1e)", error_of(scattered, calc_Csca(reference)),
                maximum(error_of.(T.𝐓, reference.𝐓)))
    end
    # Without absorption, the particle scatters exactly the light that it removes from the beam
    @printf(". Scattered and removed light differ by %.0e", Float64(abs(removed - scattered) / abs(removed)))
    calls[] == 0 || @printf(". %d products in %.2f s", calls[], seconds[])
    if steps[] > 0
        systems = order + 1
        @printf(". %.1f steps for each of %d systems, %d solved in FP128", steps[] / systems, systems, slow[])
    end
    println()
    flush(stdout)
    return T
end

function with_crtblas(mode, solve, reference)
    Device(ARGS[1]; accuracy = mode) do device
        TM.PRODUCT[] = function (L, R_re, R_im)
            n = size(R_re, 2)
            X = multiply(device, transpose(L), [R_re R_im])
            return complex.(X[:, 1:n], X[:, (n + 1):(2n)])
        end
        TM.SOLVER[] = solve ? (P, Q) -> refined_solve((A, B) -> multiply(device, A, B), P, Q) : nothing
        try
            measure(solve ? "solver" : mode, Float128, reference)
        catch err
            err isa CrtblasError || rethrow()
            println(mode, ": ", err.message)
        finally
            TM.PRODUCT[] = TM.SOLVER[] = nothing
        end
    end
end

function main()
    println("Radius $(ARGS[2]), height $(ARGS[3]), order $order, $points points, $(Threads.nthreads()) threads")
    setprecision(BigFloat, 320)
    reference = "reference" in variants ? measure("reference", BigFloat, nothing) : nothing
    "fp64" in variants && measure("fp64", Float64, reference)
    "fp128" in variants && measure("fp128", Float128, reference)
    "accurate" in variants && with_crtblas(:accurate, false, reference)
    "fast" in variants && with_crtblas(:fast, false, reference)
    "solver" in variants && with_crtblas(:fast, true, reference)
end
main()
