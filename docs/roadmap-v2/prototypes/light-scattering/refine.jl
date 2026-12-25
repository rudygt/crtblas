# Linear systems in FP128 with nothing but fast FP128 products: solve in FP64, then correct the result
# (iterative refinement).

largest(z) = max(abs(real(z)), abs(imag(z)))
power(x) = iszero(x) ? 0 : exponent(x)
scale(z, e) = Complex(ldexp(real(z), e), ldexp(imag(z), e))

const steps, slow = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)

"""
    refined_solve(product, P, Q)

`P / Q` for complex matrices of `Float128`. `product(A, B)` multiplies two real matrices, for example on a GPU.

Every step solves for the remaining error in FP64, with one LU factorization by LAPACK. It adds as many correct
digits as FP64 gets right for this matrix. If FP64 gets none right, the system is solved in FP128 instead.
"""
function refined_solve(product, P::Matrix{C}, Q::Matrix{C}) where {C}
    n = size(Q, 1)
    # Powers of two for the rows and columns of Q, so that the largest entry of each is about 1
    row = [-power(maximum(largest, view(Q, i, :))) for i in 1:n]
    S = [scale(Q[i, j], row[i]) for i in 1:n, j in 1:n]
    column = [-power(maximum(largest, view(S, :, j))) for j in 1:n]
    S = [scale(S[i, j], column[j]) for i in 1:n, j in 1:n]
    B = [scale(P[i, j], column[j]) for i in 1:n, j in 1:n]
    F = lu(ComplexF64.(S); check = false)
    in_fp128() = (Threads.atomic_add!(slow, 1); P / lu(Q))
    issuccess(F) || return in_fp128()

    real_S = [real(S) imag(S); -imag(S) real(S)]
    X = zeros(C, n, n) # X * S = B
    R = B              # what is missing: B - X * S
    before = Inf
    for _ in 1:15
        r = [power(maximum(largest, view(R, i, :))) for i in 1:n]
        D = ComplexF64[scale(R[i, j], -r[i]) for i in 1:n, j in 1:n] / F
        change = 0.0 # largest correction, relative to the largest entry of its row
        for i in 1:n
            for j in 1:n
                X[i, j] += scale(C(D[i, j]), r[i])
            end
            x = maximum(largest, view(X, i, :))
            iszero(x) && continue
            change = max(change, Float64(ldexp(typeof(x)(maximum(largest, view(D, i, :))), r[i]) / x))
        end
        Threads.atomic_add!(steps, 1)
        isfinite(change) || return in_fp128()
        if change > before / 4 # no more progress: finished, or FP64 is not enough for this matrix
            before < 1e-30 || return in_fp128()
            break
        end
        change < 1e-32 && break
        before = change
        Y = product([real(X) imag(X)], real_S)
        R = [B[i, j] - Complex(Y[i, j], Y[i, n + j]) for i in 1:n, j in 1:n]
    end
    return [scale(X[i, j], row[j]) for i in 1:n, j in 1:n]
end
