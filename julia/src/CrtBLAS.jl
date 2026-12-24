"""
Fast FP128 (quad precision) and FP64 matrix products and eigenvalues on consumer GPUs.

    Device() do gpu
        C = matmul(gpu, A, B)
        values, vectors = eigh(gpu, S)
    end

Without the first argument, `matmul`, `matmul!` and `eigh` use a shared default device.

Write decimal constants as `parse(Float128, "0.1")`. The literal `0.1` has already been rounded to
FP64.
"""
module CrtBLAS

using Artifacts: artifact_hash, artifact_path
using Libdl: dlopen, dlsym
using LinearAlgebra
using Quadmath: Float128

export CrtblasError, Device, eigh, list_devices, matmul, matmul!

"The GPU could not do the computation. The message says why."
struct CrtblasError <: Exception
    message::String
end
Base.showerror(io::IO, e::CrtblasError) = print(io, "CrtblasError: ", e.message)

# --- C interface (include/crtblas.h and src/eigh_capi.cpp) ---

const COL_MAJOR = Cint(102)
const NO_TRANS, TRANS = Cint(111), Cint(112)
const ERR_FALLBACK = 1
const ACCURACY = (fast = Cint(0), accurate = Cint(1), strict = Cint(2))
const NONFINITE = "the input contains NaN or infinity"
const FLAG_NONFINITE, FLAG_SPREAD, FLAG_TRUNCATED = 0x1, 0x2, 0x4

# crtblas_f128_t. C passes this struct in integer registers, unlike __float128.
struct F128
    lo::UInt64
    hi::UInt64
end
Base.cconvert(::Type{F128}, x::Float128) =
    (bits = reinterpret(UInt128, x); F128(bits % UInt64, (bits >> 64) % UInt64))

struct Info
    index::UInt32
    name::NTuple{256,UInt8}
    vendor_id::UInt32
    device_type::UInt32
    has_dp4a_signed::Cint
    has_dp4a_unsigned::Cint
    has_coop_matrix::Cint
    has_fp64::Cint
    has_int64::Cint
    subgroup_size::UInt32
    max_shared_mem::UInt32
end

struct Timing
    split_ms::Float64
    gemm_ms::Float64
    reconstruct_ms::Float64
    total_gpu_ms::Float64
    total_wall_ms::Float64
    flags::UInt32
    max_spread::UInt32
end

const LIBRARY = Ref(C_NULL)

"Path of the native library: `CRTBLAS_LIBRARY`, or the prebuilt one that Pkg downloads (Artifacts.toml)."
function library_path()
    path = get(ENV, "CRTBLAS_LIBRARY", "")
    isempty(path) || return path
    hash = artifact_hash("crtblas", joinpath(pkgdir(CrtBLAS), "Artifacts.toml"))
    hash === nothing && throw(CrtblasError("there is no prebuilt library for this platform, only for Linux and " *
        "Windows on x86-64. Set CRTBLAS_LIBRARY to use your own build of libcrtblas_eigh"))
    return joinpath(artifact_path(hash), "crtblas", Sys.iswindows() ? "crtblas_eigh.dll" : "libcrtblas_eigh.so")
end

"Address of a C function. Loads the library at the first call; `dlopen` may safely run twice."
function symbol(name::Symbol)
    if LIBRARY[] == C_NULL
        path = library_path()
        LIBRARY[] = try
            dlopen(path)
        catch error
            throw(CrtblasError("could not load $path: $(sprint(showerror, error)). crtblas needs the Vulkan loader, " *
                "which comes with the GPU driver on Windows and with a package such as libvulkan1 on Linux"))
        end
    end
    return dlsym(LIBRARY[], name)
end

# For the slow calls. With `gc_safe`, which needs Julia 1.12, other Julia threads can collect garbage in
# the meantime. In older versions they wait until the call returns.
macro slow_ccall(call)
    return esc(VERSION >= v"1.12" ? :(@ccall gc_safe = true $call) : :(@ccall $call))
end

for (name, T, Scalar) in ((:crtblas_dgemm, Float64, Cdouble), (:crtblas_qgemm, Float128, F128))
    @eval gemm(ctx, transA, transB, m, n, k, α::$T, A, lda, B, ldb, β::$T, C, ldc, timing) =
        @slow_ccall $(Expr(:$, :(symbol($(QuoteNode(name))))))(
            ctx::Ptr{Cvoid}, COL_MAJOR::Cint, transA::Cint, transB::Cint, m::Int64, n::Int64, k::Int64,
            α::$Scalar, A::Ptr{$T}, lda::Int64, B::Ptr{$T}, ldb::Int64, β::$Scalar, C::Ptr{$T}, ldc::Int64,
            timing::Ptr{Timing})::Cint
end

# --- Devices ---

"A Vulkan device: `index` (from 0), `name`, `usable` (supports everything crtblas needs) and
`tensor_cores` (uses the fast cooperative-matrix path)."
struct DeviceInfo
    index::Int
    name::String
    usable::Bool
    tensor_cores::Bool
end

function DeviceInfo(info::Info)
    name = String(collect(Iterators.takewhile(!iszero, info.name)))
    usable = all(!iszero, (info.has_dp4a_signed, info.has_dp4a_unsigned, info.has_fp64, info.has_int64))
    return DeviceInfo(info.index, name, usable, !iszero(info.has_coop_matrix))
end

"""
    list_devices()

Return a `CrtBLAS.DeviceInfo` for every Vulkan device.
"""
function list_devices()
    count = @slow_ccall $(symbol(:crtblas_list_devices))(C_NULL::Ptr{Info}, 0::Cint)::Cint
    infos = Vector{Info}(undef, max(count, 0))
    if count > 0
        found = @slow_ccall $(symbol(:crtblas_list_devices))(infos::Ptr{Info}, count::Cint)::Cint
        resize!(infos, clamp(found, 0, count))
    end
    return DeviceInfo.(infos)
end

"""
    Device(spec = nothing; accuracy = :fast)
    Device(f::Function, spec = nothing; accuracy = :fast)

Open one GPU. The second form is for `do` blocks: it closes the device when `f` returns.

`spec` is a device index as shown by [`list_devices`](@ref) (from 0) or part of a device name, such as
`Device("4070")`. By default the `CRTBLAS_DEVICE` environment variable or the best available GPU is used.

`accuracy = :fast` is accurate relative to the largest entries of each row of `A` and column of `B`.
`:accurate` throws a [`CrtblasError`](@ref) if those entries differ so much in size that small ones would
lose many digits. `:strict` throws one if any input digit would be lost. `eigh` always uses `:fast`.

`close` frees the GPU memory at a known point; otherwise the garbage collector does it at some time.
Calls from several threads are safe and run one after another.
"""
mutable struct Device
    @atomic ctx::Ptr{Cvoid}
    const lock::ReentrantLock
    const accuracy::Cint
    const info::DeviceInfo

    function Device(spec::Union{Nothing,Integer,AbstractString} = nothing; accuracy::Symbol = :fast)
        haskey(ACCURACY, accuracy) ||
            throw(ArgumentError("accuracy must be one of $(join(repr.(keys(ACCURACY)), ", ")), got $(repr(accuracy))"))
        ctx = C_NULL
        # The library takes an index that does not exist for a part of a name.
        if !(spec isa Integer) || 0 <= spec < length(list_devices())
            name = spec === nothing ? "" : string(spec)
            ctx = @slow_ccall $(symbol(:crtblas_create))(name::Cstring)::Ptr{Cvoid}
        end
        if ctx == C_NULL
            found = ["$(d.index): $(d.name)$(d.usable ? "" : " (not usable)")" for d in list_devices()]
            which = spec === nothing ? "the default device" : "device $(repr(spec))"
            throw(CrtblasError("could not open $which. Vulkan devices: $(isempty(found) ? "none" : join(found, ", "))"))
        end
        info = @ccall $(symbol(:crtblas_device_info))(ctx::Ptr{Cvoid})::Ptr{Info}
        return finalizer(destroy, new(ctx, ReentrantLock(), ACCURACY[accuracy], DeviceInfo(unsafe_load(info))))
    end
end

function Device(f::Function, args...; kwargs...)
    device = Device(args...; kwargs...)
    try
        return f(device)
    finally
        close(device)
    end
end

# As a finalizer this must not wait for the lock. It does not have to: `with_context` keeps a context
# that is in use out of the Device.
function destroy(device::Device)
    ctx = @atomicswap device.ctx = C_NULL
    ctx == C_NULL || @ccall $(symbol(:crtblas_destroy))(ctx::Ptr{Cvoid})::Cvoid
    return nothing
end

"""
    close(device::Device)

Free the GPU resources. Waits for a running computation. Repeated calls are harmless.
"""
Base.close(device::Device) = @lock device.lock destroy(device)
Base.isopen(device::Device) = @lock device.lock (@atomic device.ctx) != C_NULL
Base.show(io::IO, device::Device) = print(io, "Device(", device.info.index, ": ", device.info.name, ")")

# Call f(ctx), one thread at a time. Ctrl-C waits until `f` returns. Julia can still force an interrupt
# through C code after many Ctrl-C in a row, which leaves the context in an unknown state. Therefore the
# context is out of the Device during the call, and the Device counts as closed if `f` does not return.
function with_context(f, device::Device, accuracy::Cint)
    @lock device.lock disable_sigint() do
        ctx = @atomicswap device.ctx = C_NULL
        ctx == C_NULL && throw(CrtblasError("this Device is closed"))
        @ccall $(symbol(:crtblas_set_accuracy))(ctx::Ptr{Cvoid}, accuracy::Cint)::Cvoid
        result = f(ctx)
        @atomic device.ctx = ctx
        return result
    end
end

const DEFAULT = Ref{Device}()
const DEFAULT_LOCK = ReentrantLock()

function default_device()
    @lock DEFAULT_LOCK begin
        isassigned(DEFAULT) && isopen(DEFAULT[]) || (DEFAULT[] = Device())
        return DEFAULT[]
    end
end

# --- Element types and memory layout ---

"""
The type the GPU computes with, for operands with a common element type `T`: `Float64` or `Float128`.
Package extensions add methods to this function and to [`to`](@ref) for more element types.
"""
worktype(::Type{T}) where {T<:Union{Float64,Float128}} = T
worktype(::Type{T}) where {T} =
    throw(ArgumentError("element type $T is not supported; convert the matrices to Float64 or Float128"))

"Convert a matrix element or a scalar."
to(::Type{T}, x) where {T} = convert(T, x)

function dense(::Type{T}, X::AbstractMatrix) where {T}
    D = Matrix{T}(undef, size(X))
    D .= to.(T, X)
    return D
end

"Can BLAS conventions (a pointer and a leading dimension) describe `X`?"
is_blas(::Type{T}, X) where {T} =
    X isa StridedMatrix{T} && stride(X, 1) == 1 && stride(X, 2) >= max(1, size(X, 1)) &&
    iszero(UInt(pointer(X)) % sizeof(T))

"Return (array, transpose flag, leading dimension) for a column-major BLAS call, copying `X` if needed."
function operand(::Type{T}, X::AbstractMatrix) where {T}
    # T is real, so the adjoint is the transpose.
    P, flag = X isa Union{Transpose,Adjoint} ? (parent(X), TRANS) : (X, NO_TRANS)
    is_blas(T, P) && return P, flag, stride(P, 2)
    return dense(T, X), NO_TRANS, size(X, 1)
end

# --- Matrix products ---

"""
    matmul([device,] A, B)

Matrix product `A * B`.

The result is a `Matrix{Float128}` if either element type is `Float128`. Otherwise integers and smaller
floating-point types are converted to `Float64`. Any `AbstractMatrix` works. Dense matrices, their
transposes and adjoints, and views of whole or partial columns are passed on without a copy.
"""
matmul(A::AbstractMatrix, B::AbstractMatrix) = matmul(default_device(), A, B)

function matmul(device::Device, A::AbstractMatrix, B::AbstractMatrix)
    T = promote_type(eltype(A), eltype(B), Float64)
    worktype(T) # throws if T is not supported
    return matmul!(device, Matrix{T}(undef, size(A, 1), size(B, 2)), A, B)
end

"""
    matmul!([device,] C, A, B, α = true, β = false)

Store `α * A * B + β * C` in `C` and return `C`, like `LinearAlgebra.mul!`.

The GPU computes in `Float128` if any of the three element types is `Float128`. `α` and `β` are converted
to the type it computes in. If an error is thrown before the result is stored, `C` keeps its contents.
"""
matmul!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, α::Number = true, β::Number = false) =
    matmul!(default_device(), C, A, B, α, β)

# @nospecialize saves compiling for every combination of array types. The GPU call takes far longer than
# the dynamic dispatch.
function matmul!(device::Device, @nospecialize(C::AbstractMatrix), @nospecialize(A::AbstractMatrix),
                 @nospecialize(B::AbstractMatrix), α::Number = true, β::Number = false)
    Base.require_one_based_indexing(C, A, B)
    (m, k), n = size(A), size(B, 2)
    size(B, 1) == k || throw(DimensionMismatch("sizes $(size(A)) and $(size(B)) do not match"))
    size(C) == (m, n) || throw(DimensionMismatch("C has size $(size(C)), but the product has size $((m, n))"))
    T = worktype(promote_type(eltype(C), eltype(A), eltype(B), Float64))
    a, b = to(T, α), to(T, β)
    isfinite(a) && isfinite(b) || throw(ArgumentError("α and β must be finite"))
    isempty(C) && return C
    if k == 0
        return iszero(b) ? fill!(C, zero(eltype(C))) : (C .= to.(eltype(C), b .* to.(T, C)))
    end
    x, transx, ldx = operand(T, A)
    y, transy, ldy = operand(T, B)
    direct = is_blas(T, C) && !Base.mightalias(C, x) && !Base.mightalias(C, y)
    out = direct ? C : iszero(b) ? Matrix{T}(undef, m, n) : dense(T, C)
    ldout = stride(out, 2)
    timing = Ref(Timing(0, 0, 0, 0, 0, 0, 0))
    status = with_context(device, device.accuracy) do ctx
        gemm(ctx, transx, transy, m, n, k, a, x, ldx, y, ldy, b, out, ldout, timing)
    end
    status == 0 || throw(CrtblasError(gemm_error(device, status, timing[].flags, (m, k, n))))
    direct || (C .= to.(eltype(C), out))
    return C
end

function gemm_error(device::Device, status, flags, size)
    status == ERR_FALLBACK || return "Vulkan error in crtblas (status $status), possibly out of GPU memory"
    iszero(flags & FLAG_NONFINITE) || return NONFINITE
    iszero(flags & (FLAG_SPREAD | FLAG_TRUNCATED)) ||
        return "entries within a row of A or a column of B differ too much in size for this accuracy mode"
    return "a product of size $(join(size, " x ")) is too large for $(device.info.name)"
end

# --- Eigenvalues ---

# Called by the library in the middle of `crtblas_eigh_f128`. It wants one eigenvector per row of a
# row-major matrix, which is one per column in Julia. An exception must not unwind through the C++ code,
# so `eigh` throws it again later. Ctrl-C works here and ends the computation.
function fp64_eigh(m::Cint, matrix::Ptr{Cdouble}, values::Ptr{Cdouble}, ok::Ptr{Cint})
    try
        reenable_sigint() do
            w, _ = solve_fp64!(unsafe_wrap(Array, matrix, (m, m)))
            copyto!(unsafe_wrap(Array, values, m), w)
        end
        unsafe_store!(ok, 1)
    catch error
        task_local_storage(:crtblas_failure)[] = error
    end
    return nothing
end

"Overwrite a symmetric matrix with its eigenvectors. Return the ascending eigenvalues and the matrix."
solve_fp64!(A::Matrix{Float64}) = LAPACK.syevd!('V', 'L', A)

"""
    eigh([device,] A)

All eigenvalues (ascending) and eigenvectors of a real symmetric matrix, computed in `Float128`, as a
`LinearAlgebra.Eigen`. The eigenvector of `values[i]` is `vectors[:, i]`.

`A` must be exactly symmetric. `Symmetric(A)` uses only the upper triangle and `Symmetric(A, :L)` only the
lower one. Errors are about 1e-34 times the largest eigenvalue. The extra digits are only meaningful if
`A` itself is known to more than FP64 precision.
"""
eigh(A::AbstractMatrix) = eigh(default_device(), A)

function eigh(device::Device, A::AbstractMatrix)
    Base.require_one_based_indexing(A)
    n = LinearAlgebra.checksquare(A)
    T = promote_type(eltype(A), Float64)
    worktype(T) # throws if T is not supported
    R = T === Float64 ? Float128 : T
    issymmetric(A) || throw(any(isnan, A) ? CrtblasError(NONFINITE) : ArgumentError(
        "A is not symmetric. Use Symmetric(A) or Symmetric(A, :L) to use only its upper or lower triangle"))
    values, rows = Vector{Float128}(undef, n), Matrix{Float128}(undef, n, n)
    n == 0 && return Eigen(R[], Matrix{R}(undef, 0, 0))
    full = dense(Float128, A) # symmetric, so row-major and column-major are the same
    failure = Ref{Any}(nothing)
    status = task_local_storage(:crtblas_failure, failure) do
        with_context(device, ACCURACY.fast) do ctx
            callback = @cfunction(fp64_eigh, Cvoid, (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}))
            @slow_ccall $(symbol(:crtblas_eigh_f128))(
                ctx::Ptr{Cvoid}, n::Cint, full::Ptr{Float128}, values::Ptr{Float128}, rows::Ptr{Float128},
                callback::Ptr{Cvoid})::Cint
        end
    end
    failure[] === nothing || throw(failure[])
    status == -1 && throw(OutOfMemoryError())
    status == 0 || throw(CrtblasError(
        status == 1 ? "$NONFINITE, or is too large" :
        status == 3 ? "a $n x $n matrix is too large for $(device.info.name)" :
        status == 4 ? "eigh did not converge" : "eigh failed (status $status)"))
    # The library returns the eigenvectors in the columns of a row-major matrix, so here they are rows.
    return Eigen(to.(R, values), dense(R, transpose(rows)))
end

end # module
