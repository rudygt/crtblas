# Repacks the libraries of a GitHub release for the Julia package. Run it after publishing a release:
#
#     julia packaging/julia_artifacts.jl 0.1.0
#     gh release upload v0.1.0 dist/crtblas-0.1.0-*-library.tar.gz
#
# It takes the libraries from the released Python packages, writes the archives to dist/, and records their
# hashes in julia/Artifacts.toml. Commit that file once the archives are uploaded.

using Downloads, Pkg, SHA
using Base.BinaryPlatforms: Platform
using Pkg.Artifacts: archive_artifact, artifact_path, bind_artifact!, create_artifact

const VERSION_NUMBER = only(ARGS)
const RELEASE = "https://github.com/rudygt/crtblas/releases/download/v$VERSION_NUMBER"
const ROOT = dirname(@__DIR__)
const PACKAGES = (
    ("linux", Platform("x86_64", "linux"; libc = "glibc"), "manylinux_2_24_x86_64.manylinux_2_28_x86_64"),
    ("windows", Platform("x86_64", "windows"), "win_amd64"),
)

mkpath(joinpath(ROOT, "dist"))
for (name, platform, tag) in PACKAGES
    wheel = Downloads.download("$RELEASE/crtblas-$VERSION_NUMBER-py3-none-$tag.whl")
    hash = create_artifact() do dir
        mktempdir() do unpacked
            run(pipeline(`$(Pkg.PlatformEngines.exe7z()) x -tzip -o$unpacked $wheel`, devnull))
            for (path, _, files) in walkdir(unpacked), file in files
                source = joinpath(path, file)
                keep = occursin(r"\.(so|dll)", file) || (occursin("licenses", path) && isfile(source))
                keep || continue
                target = joinpath(dir, occursin("licenses", path) ? file : relpath(source, unpacked))
                mkpath(dirname(target))
                cp(source, target)
                chmod(target, 0o755) # Windows loads only executable files
            end
        end
    end
    archive = joinpath(ROOT, "dist", "crtblas-$VERSION_NUMBER-$name-x86_64-library.tar.gz")
    archive_artifact(hash, archive)
    bind_artifact!(joinpath(ROOT, "julia", "Artifacts.toml"), "crtblas", hash; platform, force = true,
                   download_info = [("$RELEASE/$(basename(archive))", bytes2hex(open(sha256, archive)))])
    println(archive, "\n", join(["  " * relpath(joinpath(p, f), artifact_path(hash)) for (p, _, fs) in walkdir(artifact_path(hash)) for f in fs], "\n"))
end
