# Lets matmul, matmul! and eigh accept and return MultiFloats.Float64x2. The GPU computes in Float128.
module CrtBLASMultiFloatsExt

using CrtBLAS: CrtBLAS
using MultiFloats: Float64x2
using Quadmath: Float128

CrtBLAS.worktype(::Type{Float64x2}) = Float128

# A Float64x2 is the sum of two Float64. Each conversion rounds once: to 113 bits, or to at least 107 bits.
CrtBLAS.to(::Type{Float128}, x::Float64x2) = convert_parts(Float128, x)
CrtBLAS.to(::Type{Float64x2}, x::Float128) = convert_parts(Float64x2, x)

function convert_parts(::Type{T}, x) where {T}
    high = Float64(x)
    return isfinite(high) ? T(high) + T(Float64(x - high)) : T(high) # Inf - Inf would give NaN
end

end # module
