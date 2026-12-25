# Spheroids of ice in FP64 with the option "stable = true" of TransitionMatrices.jl, which loses fewer digits
#
#   julia -t 4 --project=<environment> stable.jl <size:axis ratio:order:points> ...
#
# The size is the radius of a sphere with the same volume. Lengths are in units of wavelength / 2 pi.

using TransitionMatrices, LinearAlgebra, Printf
LinearAlgebra.BLAS.set_num_threads(1)
function one(F, size, ratio, order, points, stable)
    c = F(size) / cbrt(F(ratio)^2)            # flat: a = ratio * c
    s = Spheroid{F, Complex{F}}(F(ratio) * c, c, Complex{F}(F(1311) / 1000))
    t = @elapsed T = transition_matrix(s, 2 * F(pi), order, points; stable)
    sca, ext = calc_Csca(T), calc_Cext(T)
    S = amplitude_matrix(T, F(pi) / 2, F(0), F(pi) / 2, F(0); λ = 2 * F(pi))
    @printf("size %3d, ratio %g, order %3d, %4d points, %-13s %7.2f s. Scattered: %-15.10g differs from removed light by %.0e. S_vv %.3f%+.3fi\n",
        size, ratio, order, points, stable ? "FP64 stable" : "FP64", t, sca, abs(ext - sca) / abs(ext), real(S[1, 1]), imag(S[1, 1]))
    flush(stdout)
end
one(Float64, 2, 3.0, 8, 40, true); one(Float64, 2, 3.0, 8, 40, false)
for text in ARGS
    v = parse.(Float64, split(text, ":"))
    try one(Float64, Int(v[1]), v[2], Int(v[3]), Int(v[4]), true) catch e; println(text, ": ", first(sprint(showerror, e), 300)) end
end
