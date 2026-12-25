# The linear systems of one particle: LU in FP128 on the CPU, against refine.jl with products from crtblas.
#
#   julia -t 16 --project=<environment> solver_bench.jl <device> <order> <points>
using TransitionMatrices, Quadmath, CrtBLAS, LinearAlgebra, Printf
const TM = TransitionMatrices
include("refine.jl")

function systems_of(device, order, points)
    systems = Tuple{Matrix{ComplexF128}, Matrix{ComplexF128}}[]
    TM.PRODUCT[] = function (L, R_re, R_im)
        n = size(R_re, 2)
        X = matmul(device, transpose(L), [R_re R_im])
        return complex.(X[:, 1:n], X[:, (n + 1):(2n)])
    end
    TM.SOLVER[] = (P, Q) -> (push!(systems, (Matrix(P), Matrix(Q))); zero(Q)) # only collects them
    r = Float128(order) / 3
    ice = Cylinder{Float128, ComplexF128}(r, 2r, ComplexF128(Float128(1311) / 1000))
    transition_matrix(ice, 2 * Float128(π), order, points)
    return systems
end

# The solutions and the best time of three runs
function solve_all(solve, systems, parallel)
    X = Vector{Matrix{ComplexF128}}(undef, length(systems))
    seconds = minimum(1:3) do _
        @elapsed if parallel
            Threads.@threads :greedy for i in eachindex(systems)
                X[i] = solve(systems[i]...)
            end
        else
            for i in eachindex(systems)
                X[i] = solve(systems[i]...)
            end
        end
    end
    return X, seconds
end

function main(order, points)
    BLAS.set_num_threads(1)
    Device(ARGS[1]; accuracy = :fast) do device
        in_fp128(P, Q) = P / lu(Q)
        refined(P, Q) = refined_solve((A, B) -> matmul(device, A, B), P, Q)
        small = systems_of(device, 8, 40)
        for solve in (in_fp128, refined), parallel in (false, true)
            solve_all(solve, small, parallel) # compiles everything
        end
        systems = systems_of(device, order, points)
        largest_system = maximum(size(Q, 1) for (P, Q) in systems)
        println("Order $order: $(length(systems)) systems with up to $largest_system unknowns, ",
                "$(Threads.nthreads()) threads")
        steps[] = slow[] = 0
        X, seconds = solve_all(refined, systems, false)
        @printf("  refine.jl, one thread:      %6.2f s, %.1f steps for each system, %d solved in FP128\n", seconds,
                steps[] / 3length(systems), slow[] ÷ 3)
        X, seconds = solve_all(refined, systems, true)
        @printf("  refine.jl, all threads:     %6.2f s\n", seconds)
        Y, seconds = solve_all(in_fp128, systems, true)
        @printf("  LU in FP128, all threads:   %6.2f s\n", seconds)
        @printf("  largest difference:         %7.1e\n", maximum(Float64.(norm.(X .- Y) ./ norm.(Y))))
        if order <= 70
            _, seconds = solve_all(in_fp128, systems, false)
            @printf("  LU in FP128, one thread:    %6.2f s\n", seconds)
        end
    end
end
main(parse(Int, ARGS[2]), parse(Int, ARGS[3]))
