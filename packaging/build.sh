#!/bin/sh
# Builds the Python packages into dist/: source, Linux x86-64 and Windows x86-64. Needs only Docker.
set -eu
cd "$(dirname "$0")/.."
mkdir -p dist
shared=$(mktemp -d)
trap 'rm -rf "$shared"' EXIT

# Runs a script in a container that has a clean copy of the tracked files.
in_container() {
    git ls-files | tar cf - -T - |
        docker run --rm -i -v "$PWD/dist:/dist" -v "$shared:/shared" -e OWNER="$(id -u):$(id -g)" "$1" \
            bash -euc "mkdir /src; cd /src; tar xf - --no-same-owner; $2; chown \$OWNER /dist/* /shared/*"
}

# Compiled shaders, for both packages, and the Windows package.
in_container ubuntu:24.04 '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -qq -y --no-install-recommends g++-mingw-w64-x86-64-posix make glslang-tools spirv-tools \
        libvulkan-dev python3-pip python3-venv >/dev/null
    make build/spv_embed.hpp
    tar cf /shared/shaders.tar build
    CRTBLAS_WHEEL_PLATFORM=win_amd64 pip wheel -q --no-deps -w /dist .'

# manylinux_2_28 packages run on any distribution with glibc 2.28 (2018) or later. The Vulkan loader
# must be the one of the system, because it has to find the installed GPU drivers.
in_container quay.io/pypa/manylinux_2_28_x86_64 '
    tar xf /shared/shaders.tar --no-same-owner
    dnf install -y -q vulkan-headers vulkan-loader-devel
    /opt/python/cp312-cp312/bin/python -m build --sdist --wheel --outdir /tmp/built
    cp /tmp/built/*.tar.gz /dist
    auditwheel repair --exclude libvulkan.so.1 --plat manylinux_2_28_x86_64 -w /dist /tmp/built/*.whl'

ls -l dist
