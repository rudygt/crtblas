# Is there a way without more digits? The main method of TransitionMatrices.jl (EBCM) at rising order, against its other
# methods (invariant imbedding, IITM) in FP64. Works with the unchanged package.
#
#   julia -t 16 --project=<environment> other_methods.jl <radius> <height> <points> <bits> <orders> <orders of IITM>
#
# <bits> is the precision of the main method: 53 for FP64, or more. Orders are separated by commas.
using TransitionMatrices, LinearAlgebra, Printf

ice(F, radius, height) = Cylinder{F, Complex{F}}(parse(F, radius), parse(F, height), Complex{F}(F(1311) / 1000))

function report(name, F, method...)
    seconds = @elapsed T = transition_matrix(ice(F, ARGS[1], ARGS[2]), 2 * F(π), method...)
    scattered, removed = calc_Csca(T), calc_Cext(T)
    @printf("  %-42s %6.2f s. Scattered: %.8g. Scattered and removed light differ by %.0e\n", name, seconds, scattered,
            Float64(abs(removed - scattered) / abs(removed)))
    flush(stdout)
end

BLAS.set_num_threads(1)
const points, bits = parse.(Int, ARGS[3:4])
const main_orders, other_orders = (parse.(Int, split(list, ",")) for list in ARGS[5:6])
const Number = bits == 53 ? Float64 : BigFloat
bits == 53 || setprecision(BigFloat, bits)

for (F, method) in ((Number, (6, 24)), (Float64, (IITM(6, 10, 24),)), (Float64, (ConformalIITM(6, 4, 12),)))
    transition_matrix(ice(F, "1", "2"), 2 * F(π), method...) # compiles everything
end
println("Radius $(ARGS[1]), height $(ARGS[2]), $points points, $(Threads.nthreads()) threads")
for order in main_orders
    report("EBCM, $bits bits, order $order", Number, order, points)
end
for order in other_orders
    for shells in (200, 800)
        report("IITM, FP64, order $order, $shells x $points", Float64, IITM(order, shells, points))
    end
    for (shells, angles) in ((60, 200), (120, 400))
        report("ConformalIITM, FP64, order $order, $shells x $angles", Float64, ConformalIITM(order, shells, angles))
    end
end
