# Tests for CrtBLAS.jl. Results are compared with BigFloat or generic Julia arithmetic, which do not use
# the library. To run without a GPU, see README.md.

using Aqua, CrtBLAS, LinearAlgebra, MultiFloats, Quadmath, Random, Test

const PACKAGE = pkgdir(CrtBLAS)
Random.seed!(1)

"Random entries that need all bits of `T`."
random(::Type{Float64}, m, n) = 2 .* rand(m, n) .- 1
random(::Type{Float128}, m, n) = (random(Float64, m, n) .+ random(Float64, m, n) .* Float128(2)^-55) ./ 3
random(::Type{Float64x2}, m, n) = Float64x2.(random(Float64, m, n)) .+ random(Float64, m, n) .* 2.0^-55

exact(A, B) = big.(A) * big.(B) # 256 bits: no error that matters here
error_of(got, want) = Float64(maximum(abs, big.(got) .- want; init = big(0.0)))
tolerance(::Type{T}) where {T} = T === Float64 ? 1e-14 : 1e-32

"Ways to store or describe the matrix X that must all give the same product."
function forms(X::Matrix{T}) where {T}
    m, n = size(X)
    padded = fill(T(99), 2m + 3, 3n + 2)
    block = view(padded, 3:m+2, 2:n+1)
    rows = view(fill(T(99), 2m, n), 1:2:2m, :)
    columns = view(fill(T(99), m, 3n), :, 1:3:3n)
    foreach(V -> copyto!(V, X), (block, rows, columns))
    turned = permutedims(X)
    turned_block = view(fill(T(99), n + 2, m + 1), 2:n+1, 1:m)
    copyto!(turned_block, turned)
    return ["Matrix" => X, "transpose" => transpose(turned), "adjoint" => turned', "view" => block,
            "row step" => rows, "column step" => columns, "reversed" => view(reverse(X), m:-1:1, n:-1:1),
            "transposed view" => transpose(turned_block), "view of a transpose" => view(transpose(turned), 1:m, 1:n),
            "PermutedDimsArray" => PermutedDimsArray(turned, (2, 1)), "reshaped" => reshape(vec(X), m, n)]
end

@testset "CrtBLAS" verbose = true begin

@testset "matmul $T" for T in (Float64, Float128)
    A, B = random(T, 67, 90), random(T, 90, 53)
    want = exact(A, B)
    got = matmul(A, B)
    @test got isa Matrix{T} && size(got) == (67, 53)
    @test error_of(got, want) < tolerance(T)
    @test error_of(A * B, want) < tolerance(T)
    T === Float128 && @test error_of(Float64.(A) * Float64.(B), want) > 1e-17 # FP64 is not enough
end

@testset "layouts $T, $m x $k x $n" for T in (Float64, Float128), (m, k, n) in ((7, 11, 5), (6, 6, 6), (1, 4, 3), (5, 1, 1))
    A, B = random(T, m, k), random(T, k, n)
    want = exact(A, B)
    @testset "$a * $b" for (a, X) in forms(A), (b, Y) in forms(B)
        @test error_of(matmul(X, Y), want) < tolerance(T)
    end
end

@testset "special matrices" begin
    S, G = random(Float128, 8, 8), random(Float128, 8, 8)
    @testset "$(nameof(typeof(X)))" for X in (Symmetric(S), Symmetric(S, :L), Hermitian(S, :L), UpperTriangular(S),
                                              UnitLowerTriangular(S), Diagonal(S), Tridiagonal(S), S'[:, :]')
        @test error_of(matmul(X, G), exact(Matrix(X), G)) < 1e-32
        @test error_of(matmul(G', transpose(X)), exact(Matrix(G'), Matrix(transpose(X)))) < 1e-32
    end
end

@testset "no copy for dense layouts" begin
    M = random(Float128, 6, 5)
    for X in (M, M', transpose(M), view(M, 2:4, 1:3), view(M, 2:4, 1:3)', view(M, :, 2:2))
        pointer_of(Y) = pointer(Y isa Adjoint || Y isa Transpose ? parent(Y) : Y)
        @test pointer(CrtBLAS.operand(Float128, X)[1]) == pointer_of(X)
    end
    bytes = zeros(UInt8, 65)
    GC.@preserve bytes begin
        # Such arrays come from memory-mapped files, for example.
        unaligned = reinterpret(Float128, unsafe_wrap(Array, pointer(bytes) + 1, (32, 2)))
        unaligned .= [1 2; 3 4]
        @test unaligned isa StridedMatrix && CrtBLAS.operand(Float128, unaligned)[1] !== unaligned
        @test matmul(unaligned, unaligned) == [7 10; 15 22]
        @test matmul!(unaligned, [1 2; 3 4], [0 1; 1 0]) == [2 1; 4 3]
    end
end

@testset "element types" begin
    A, B = rand(9, 7), rand(7, 8)
    @test error_of(matmul(A, Float128.(B)), exact(A, B)) < 1e-32
    @test eltype(matmul(A, Float128.(B))) == eltype(matmul(Float128.(A), B)) == Float128
    @test matmul(Float32.(A), B) isa Matrix{Float64}
    @test error_of(matmul(Float32.(A), Float32.(B)), exact(Float32.(A), Float32.(B))) < 1e-14
    @test matmul([1 2], [3; 4;;]) == [11;;] && matmul([true true], [1//2; 1//4;;]) == [0.75;;]
    @test matmul([2^62 + 1;;], Float128[1;;])[1] == 2^62 + 1 # no detour through FP64
    @test matmul([1//3;;], Float128[1;;])[1] == Float128(1) / 3
    Az = ComplexF64.(rand(9, 7), rand(9, 7))
    Bz = ComplexF64.(rand(7, 8), rand(7, 8))
    @test matmul(Az, Bz) isa Matrix{ComplexF64}
    @test error_of(matmul(Az, Bz), exact(Az, Bz)) < 1e-13
    @test error_of(matmul(Az', Az), exact(Az', Az)) < 1e-13
    @test error_of(matmul(transpose(Az), Az), exact(transpose(Az), Az)) < 1e-13
    @test error_of(matmul(ComplexF32.(Az), B), exact(ComplexF32.(Az), B)) < 1e-13
    Cz = ComplexF64.(rand(9, 8), rand(9, 8))
    @test error_of(matmul!(copy(Cz), Az, Bz, 1.5 - 0.5im, 0.25 + 0.75im),
                   (1.5 - 0.5im) .* exact(Az, Bz) .+ (0.25 + 0.75im) .* big.(Cz)) < 1e-13
    @test_throws ArgumentError eigh(Complex{Float64}[1;;])
    for bad in (ComplexF128[1;;], BigFloat[1;;], Float64x3[1;;], Any[1;;])
        @test_throws ArgumentError matmul(bad, ones(1, 1))
        @test_throws ArgumentError matmul!(zeros(1, 1), ones(1, 1), bad)
        @test_throws ArgumentError eigh(bad)
    end
end

@testset "matmul! $T" for T in (Float64, Float128)
    m, k, n = 6, 9, 7
    A, B, C0 = random(T, m, k), random(T, k, n), random(T, m, n)
    third = one(T) / 3
    @testset "α = $α, β = $β" for (α, β) in ((true, false), (-1, false), (third, false), (0, false), (true, true),
                                             (2.5, -0.5), (1 // 3, third), (0, third))
        want = T(α) .* exact(A, B) .+ T(β) .* big.(C0)
        start = β == 0 ? fill(T(NaN), m, n) : C0 # C must not be read if β == 0
        @testset "$(first(forms(C0)[i]))" for i in eachindex(forms(C0))
            C = last(forms(copy(start))[i])
            @test matmul!(C, A, B, α, β) === C
            @test error_of(C, want) < tolerance(T)
        end
    end
    padded = fill(T(5), m + 2, n + 2)
    matmul!(view(padded, 2:m+1, 2:n+1), A, B)
    padded[2:m+1, 2:n+1] .= 5
    @test all(==(5), padded) # nothing outside the view was written
end

@testset "matmul! with other types and shared memory" begin
    A, B = random(Float128, 6, 6), random(Float128, 6, 6)
    want = exact(A, B)
    for T in (Float32, Float64, Float128)
        @test error_of(matmul!(ones(T, 6, 6), A, B, 1, 2), want .+ 2) < 8 * eps(T)
    end
    low = Float128.(Float64.(A)), Float128.(Float64.(B))
    @test matmul!(zeros(Float128, 6, 6), Float64.(A), Float64.(B)) == matmul(low...) # the type of C counts
    @test error_of(matmul!((X = copy(A); X), X, B), want) < 1e-32
    @test error_of(matmul!((X = copy(B); X), A, X), want) < 1e-32
    @test error_of(matmul!((X = copy(A); X'), X, B), want) < 1e-32
    @test_throws InexactError matmul!(zeros(Int, 6, 6), A, B)
    @test_throws Exception matmul!(UpperTriangular(zeros(6, 6)), A, B)
end

@testset "empty matrices" begin
    @test size(matmul(zeros(0, 3), zeros(3, 2))) == (0, 2)
    @test matmul(zeros(Float128, 2, 0), zeros(0, 3)) == zeros(2, 3)
    @test matmul(zeros(Float128, 2, 0), zeros(0, 3)) isa Matrix{Float128}
    @test matmul!(fill(NaN, 2, 3), zeros(2, 0), zeros(0, 3)) == zeros(2, 3)
    @test matmul!(fill(4.0, 2, 3), zeros(2, 0), zeros(0, 3), 1, 0.5) == fill(2.0, 2, 3)
end

@testset "errors" begin
    A = ones(3, 3)
    @test_throws DimensionMismatch matmul(A, ones(2, 3))
    @test_throws DimensionMismatch matmul!(ones(3, 2), A, A)
    @test_throws ArgumentError matmul!(ones(3, 3), A, A, NaN)
    @test_throws ArgumentError matmul!(ones(3, 3), A, A, 1, Inf)
    @testset "$T, $bad" for T in (Float64, Float128), bad in (NaN, Inf)
        X = T.(A)
        X[2, 1] = bad
        C = fill(T(7), 3, 3)
        @test_throws "NaN or infinity" matmul!(C, X, A)
        @test C == fill(7, 3, 3)
        isnan(bad) && @test_throws "NaN or infinity" eigh(X)
        @test_throws CrtblasError eigh(Symmetric(X, :L))
    end
    @test_throws "too large for" matmul(ones(1, 140_000), ones(140_000, 1))
    @test_throws "accuracy must be one of" Device(accuracy = :exact)
    @test_throws "no-such-gpu" Device("no-such-gpu")
    @test_throws "could not open device 256" Device(256) # not a part of the name
    @test_throws "could not open device -1" Device(-1)
end

@testset "devices" begin
    Device() do gpu
        info = gpu.info
        @test info == list_devices()[info.index+1] == Device(d -> d.info, info.index)
        @test info.usable && occursin(info.name, repr(gpu))
        @test Device(d -> d.info.name, info.name) == info.name
    end
end

@testset "accuracy modes" begin
    A = Matrix{Float128}(I, 40, 40)
    A[1, 1] = parse(Float128, "1.1")
    A[1, 2] = parse(Float128, "1.1e-40")
    matmul(A, A)
    accurate, strict = Device(accuracy = :accurate), Device(accuracy = :strict)
    @test_throws "differ too much" matmul(accurate, A, A)
    A[1, 2] = parse(Float128, "1.1e-3")
    @test matmul(accurate, A, A) isa Matrix
    @test_throws "differ too much" matmul(strict, A, A)
    @test Float64(eigh(strict, Symmetric(A)).values[end]) ≈ 1.1 rtol = 1e-4 # eigh always uses :fast
end

@testset "eigh" begin
    n = 70
    G = random(Float128, n, n)
    A = G + G'
    E = eigh(A)
    @test E isa Eigen{Float128,Float128,Matrix{Float128},Vector{Float128}} && issorted(E.values)
    top = Float64(maximum(abs, E.values))
    V = E.vectors
    @test error_of(exact(A, V), big.(V) .* big.(E.values')) < 1e-32 * top
    @test error_of(exact(V', V), I(n)) < 1e-32
    @test Float64.(E.values) ≈ eigvals(Symmetric(Float64.(A))) rtol = 1e-13
    @test error_of(Matrix(E), big.(A)) < 1e-31 * top

    # Only the chosen triangle may be used, whatever the memory layout.
    @testset "$uplo, $(first(forms(A)[i]))" for uplo in (:U, :L), i in eachindex(forms(A))
        X = last(forms(copy(A))[i])
        for ij in CartesianIndices(X)
            (uplo === :U ? ij[1] > ij[2] : ij[1] < ij[2]) && (X[ij] = 99)
        end
        @test_throws "not symmetric" eigh(X)
        for wrapper in (Symmetric, Hermitian)
            got = eigh(wrapper(X, uplo))
            @test got.values == E.values && got.vectors == V
        end
        uplo === :U && @test eigh(Symmetric(X)).values == E.values
    end

    F = eigh(Float64.(A)) # exact arithmetic on FP64 input, not an FP64 result
    @test F.values isa Vector{Float128}
    @test error_of(exact(Float64.(A), F.vectors), big.(F.vectors) .* big.(F.values')) < 1e-32 * top
end

@testset "close eigenvalues" begin
    n = 60
    gap = parse(Float128, "1e-25")
    Q = Float128.(Matrix(qr(randn(n, n)).Q))
    for _ in 1:3
        Q = Q * (3I - Q'Q) / 2 # orthogonal to FP128 accuracy
    end
    want = Float128.(repeat(1:n÷2, inner = 2))
    want[2:2:end] .+= gap
    values = eigh(Symmetric(Q * Diagonal(want) * Q')).values
    @test error_of(values, want) < 1e-31
    @test Float64((values[2] - values[1]) / gap) ≈ 1 rtol = 1e-5
end

@testset "small and special eigenproblems" begin
    @test eigh([2.0;;]).values == [2] && abs.(eigh([2.0;;]).vectors) == [1;;]
    @test eigh([2 1; 1 2]).values ≈ [1, 3] rtol = 1e-33
    @test eigh([1//3 0; 0 1]).values[1] ≈ Float128(1) / 3 rtol = 1e-33
    @test eigh(SymTridiagonal([2.0, 2.0], [1.0])).values ≈ [1, 3] rtol = 1e-33
    @test size(eigh(zeros(0, 0)).vectors) == (0, 0)
    @test eigh(zeros(4, 4)).values == zeros(4) && eigh(zeros(4, 4)).vectors == I
    @test_throws DimensionMismatch eigh(ones(2, 3))
end

@testset "Float64x2" begin
    A, B, C = random(Float64x2, 9, 7), random(Float64x2, 7, 8), random(Float64x2, 9, 8)
    @test matmul(A, B) isa Matrix{Float64x2} && matmul(Float64.(A), B) isa Matrix{Float64x2}
    @test error_of(matmul(A, B), exact(A, B)) < 1e-31
    @test error_of(matmul(B', A'), exact(A, B)') < 1e-31
    @test error_of(matmul!(copy(C), A, B, Float64x2(1) / 3, -2), exact(A, B) ./ 3 .- 2 .* big.(C)) < 1e-31
    E = eigh(Symmetric(A'A, :L))
    @test E isa Eigen{Float64x2,Float64x2,Matrix{Float64x2},Vector{Float64x2}}
    @test error_of(exact(E.vectors .* E.values', E.vectors'), big.(Matrix(Symmetric(A'A, :L)))) < 1e-30

    quad(x) = CrtBLAS.to(Float128, x)
    pair(x) = CrtBLAS.to(Float64x2, x)
    for x in vec(A), scale in (1.0, 2.0^900, 2.0^-900)
        @test big(quad(x * scale)) == big(x * scale) && pair(quad(x * scale)) === x * scale
    end
    @test all(x -> abs(big(pair(x)) - big(x)) <= abs(big(x)) * big(2.0)^-107, random(Float128, 100, 1))
    @test quad(Float64x2(Inf)) == Inf && quad(Float64x2(-Inf)) == -Inf && isnan(quad(Float64x2(NaN)))
    @test isinf(pair(Float128(2)^2000)) && isnan(pair(Float128(NaN))) && iszero(pair(Float128(0)))
end

# Windows has no `kill`, so the tests with Ctrl-C are skipped there.
signal_self() = @ccall kill(getpid()::Cint, 2::Cint)::Cint

@testset "exceptions and Ctrl-C in the FP64 callback" begin
    gpu, A, uninterrupted = Device(), Matrix(1.0I, 5, 5), Ref(false)
    eigh(gpu, A)
    try
        @eval CrtBLAS solve_fp64!(A::Matrix{Float64}) = throw(LAPACKException(3))
        @test_throws LAPACKException eigh(gpu, A)
        if !Sys.iswindows()
            Base.exit_on_sigint(false)
            @eval CrtBLAS function solve_fp64!(A::Matrix{Float64})
                $signal_self()
                foreach(_ -> (Libc.systemsleep(0.01); GC.safepoint()), 1:100)
                $uninterrupted[] = true
                error("Ctrl-C did not work")
            end
            @test_throws InterruptException eigh(gpu, A)
            @test !uninterrupted[]
        end
    finally
        Base.exit_on_sigint(true)
        @eval CrtBLAS solve_fp64!(A::Matrix{Float64}) = LAPACK.syevd!('V', 'L', A)
    end
    @test eigh(gpu, A).values == ones(5) # the device still works
end

@testset "Ctrl-C waits for the C code" begin
    gpu, finished = Device(), Ref(false)
    if !Sys.iswindows()
        Base.exit_on_sigint(false)
        @test_throws InterruptException begin
            CrtBLAS.with_context(gpu, Cint(0)) do _
                signal_self()
                foreach(_ -> (Libc.systemsleep(0.01); GC.safepoint()), 1:10)
                finished[] = true
            end
            foreach(_ -> (Libc.systemsleep(0.01); GC.safepoint()), 1:500)
        end
        Base.exit_on_sigint(true)
        @test finished[] && isopen(gpu)
    end
    # A call that did not return leaves the context in an unknown state: do not use it again.
    @test_throws InterruptException CrtBLAS.with_context(_ -> throw(InterruptException()), gpu, Cint(0))
    @test !isopen(gpu)
    @test_throws "closed" matmul(gpu, ones(2, 2), ones(2, 2))
end

@testset "threads and garbage collection" begin
    jobs = [(random(Float128, 40, 40), random(Float128, 40, 40)) for _ in 1:12]
    gpu, stop = Device(), Threads.Atomic{Bool}(false)
    collector = Threads.@spawn while !stop[]
        GC.gc(false)
        sleep(0.001) # without a pause, a thread that compiles code would never continue
    end
    products = fetch.([Threads.@spawn matmul(gpu, view(A, :, :), copy(B)') for (A, B) in jobs])
    values = fetch.([Threads.@spawn eigh(isodd(i) ? gpu : Device(), Symmetric(jobs[i][1])).values for i in eachindex(jobs)])
    stop[] = true
    wait(collector)
    @test all(error_of(C, exact(A, B')) < 1e-32 for (C, (A, B)) in zip(products, jobs))
    @test all(values[i] == eigh(Symmetric(jobs[i][1])).values for i in eachindex(jobs))
end

@testset "DeviceMatrix $T" for T in (Float64, Float128)
    Device() do gpu
        A, B = random(T, 37, 41), random(T, 41, 29)
        dA = upload(gpu, A)
        dB = upload(gpu, B)
        @test dA isa DeviceMatrix{T} && size(dA) == (37, 41) && isopen(dA)
        dC = matmul(gpu, dA, dB)
        @test dC isa DeviceMatrix{T} && size(dC) == (37, 29)
        @test error_of(Array(dC), exact(A, B)) < tolerance(T)
        @test Array(transpose(dA)) == Matrix(transpose(A))

        # Reusable output buffer + zero-copy adjoint + A == B aliasing (dA' * dA)
        dG = DeviceMatrix{T}(undef, gpu, 41, 41)
        @test matmul!(gpu, dG, dA', dA) === dG
        @test error_of(download(dG), exact(A', A)) < tolerance(T)

        # Chained GPU-resident matmul
        dChain = matmul(gpu, dC, dC')
        @test error_of(download(dChain), exact(A * B, (A * B)')) < tolerance(T) * 100

        # In-place upload!, which must not round
        T === Float64 && @test_throws "would round it" upload!(dB, Float128.(B))
        upload!(dB, -B)
        @test error_of(download(matmul(gpu, dA, dB)), exact(A, -B)) < tolerance(T)

        # Aliasing & closed guards
        @test_throws ArgumentError matmul!(gpu, dA, dA, dA')
        close(dA)
        @test !isopen(dA)
        for f in (() -> download(dA), () -> upload!(dA, A), () -> matmul(gpu, dA, dB),
                  () -> matmul!(gpu, dC, dA, dB))
            @test_throws "DeviceMatrix is closed" f()
            @test isopen(gpu) && Array(dB) == -B # the device still works
        end

        # α and β
        X = random(T, 29, 29)
        dX = upload(gpu, X)
        for (α, β) in ((1, 0), (-1, 0), (0, 0), (0, 1), (2, 0), (1, 1), (0, 2), (1, -0.5))
            upload!(dX, X)
            if T === Float64 || (α, β) in ((1, 0), (-1, 0), (0, 0), (0, 1))
                @test error_of(Array(matmul!(dX, dB', dB, α, β)), α .* exact(B', B) .+ β .* big.(X)) < tolerance(T)
            else
                @test_throws ArgumentError matmul!(dX, dB', dB, α, β)
                @test Array(dX) == X
            end
        end
        close(dB); close(dC); close(dG); close(dChain)
    end
end

@testset "close" begin
    gpu = Device()
    @test isopen(gpu) && matmul(gpu, [1.0;;], [1.0;;]) == [1;;]
    close(gpu)
    close(gpu)
    @test !isopen(gpu)
    @test_throws "closed" matmul(gpu, ones(2, 2), ones(2, 2))
    @test_throws "closed" eigh(gpu, ones(2, 2))
    leaked = Ref{Device}()
    @test_throws ErrorException Device(d -> (leaked[] = d; error("in the block")))
    @test !isopen(leaked[])
    close(CrtBLAS.default_device())
    @test matmul([2.0;;], [3.0;;]) == [6;;] # opened again
    foreach(_ -> Device(), 1:20)
    GC.gc() # runs the finalizers
    @test matmul([2.0;;], [3.0;;]) == [6;;]
end

"Run Julia code in a new process. Return whether it succeeded, and its output."
function run_julia(code; env...)
    output = IOBuffer()
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    process = run(pipeline(ignorestatus(addenv(command, (string(k) => v for (k, v) in env)...)); stdout = output, stderr = output))
    return success(process), String(take!(output))
end

@testset "finding the library" begin
    ok, output = run_julia("using CrtBLAS; list_devices()"; CRTBLAS_LIBRARY = "/no/such/library.so")
    @test !ok && occursin("/no/such/library.so", output)
    # Without the variable, the prebuilt library that Pkg installed is used.
    ok, output = run_julia("using CrtBLAS; list_devices(); print(CrtBLAS.library_path())"; CRTBLAS_LIBRARY = "")
    @test ok && occursin("artifacts", output)
end

@testset "exit while the GPU is in use" begin
    ok, output = run_julia("""
        using CrtBLAS
        A = rand(300, 300)
        gpus = [Device() for _ in 1:3]
        matmul(gpus[1], A, A)
        for g in gpus
            Threads.@spawn while true; matmul(g, A, A); end
        end
        sleep(0.5)"""; JULIA_NUM_THREADS = "4")
    @test ok && isempty(output)
end

@testset "example and README" begin
    example = joinpath(PACKAGE, "examples", "quickstart.jl")
    ok, output = run_julia("include($(repr(example)))") # ends with its own assertions
    @test ok && occursin("relative error", output)
    @test occursin(read(example, String), read(joinpath(PACKAGE, "README.md"), String))
end

@testset "Aqua" begin
    Aqua.test_all(CrtBLAS) # includes a check for type piracy
end

end # CrtBLAS
