# Time for each particle if several processes compute flat particles of ice in FP128 at the same time
#
#   julia --project=<environment> many_particles.jl <GPU, or cpu> <processes> <threads> <particles> <size:order:points>
#
# Threads and particles are for each process. The particles are the same as in spheroid.jl.

using TransitionMatrices, Quadmath, CrtBLAS, LinearAlgebra, Printf
const TM = TransitionMatrices
include("refine.jl")

function compute(size, order, points)
    c = size / cbrt(Float128(9))
    index = Complex{Float128}(Float128(1311) / 1000)
    return transition_matrix(Spheroid{Float128, Complex{Float128}}(3c, c, index), 2 * Float128(π), order, points)
end

function work(device, particles, particle, folder, number)
    BLAS.set_num_threads(1) # the systems are solved in the threads of Julia
    if device !== nothing
        TM.PRODUCT[] = function (L, R_re, R_im)
            n = size(R_re, 2)
            X = matmul(device, transpose(L), [R_re R_im])
            return complex.(X[:, 1:n], X[:, (n + 1):(2n)])
        end
        TM.SOLVER[] = (P, Q) -> refined_solve((A, B) -> matmul(device, A, B), P, Q)
    end
    compute(5, 16, 60) # a small particle first, so that Julia compiles everything before the clock starts
    touch(joinpath(folder, "ready_$number"))
    while !isfile(joinpath(folder, "go"))
        sleep(0.01)
    end
    for _ in 1:particles
        @printf("%.10g\n", calc_Csca(compute(parse.(Int, split(particle, ":"))...)))
    end
end

if ARGS[1] == "worker"
    gpu, particles, particle, folder, number = ARGS[2:end]
    run_with(device) = work(device, parse(Int, particles), particle, folder, number)
    gpu == "cpu" ? run_with(nothing) : Device(run_with, gpu; accuracy = :fast)
else
    gpu, particle = ARGS[1], ARGS[5]
    processes, threads, particles = parse.(Int, ARGS[2:4])
    mktempdir() do folder
        output(i) = joinpath(folder, "result_$i")
        julia = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t $threads`
        jobs = [run(pipeline(`$julia $(@__FILE__) worker $gpu $particles $particle $folder $i`; stdout = output(i)); wait = false)
                for i in 1:processes]
        while count(startswith("ready_"), readdir(folder)) < processes
            any(process_exited, jobs) && error("a process stopped early")
            sleep(0.1)
        end
        sleep(1)
        seconds = @elapsed begin
            touch(joinpath(folder, "go"))
            foreach(wait, jobs)
        end
        all(success, jobs) || error("a process failed")
        results = join(unique(reduce(vcat, readlines.(output.(1:processes)))), ", ")
        @printf("%s: %d processes with %d threads, %d particles, %s: %.2f s for each. Scattered: %s\n",
            gpu, processes, threads, processes * particles, particle, seconds / (processes * particles), results)
    end
end
