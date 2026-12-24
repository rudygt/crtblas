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
