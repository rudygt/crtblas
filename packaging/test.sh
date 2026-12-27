#!/bin/sh
# Tests the Linux package in dist/ in a clean container, on Mesa's CPU Vulkan driver. Needs only Docker.
# Usage: packaging/test.sh [PYTHON_VERSION]
set -eu
cd "$(dirname "$0")/.."

git ls-files tests/test_python.py tests/test_numpy_shim.py examples docs | tar cf - -T - |
    docker run --rm -i -v "$PWD/dist:/dist:ro" -e CRTBLAS_DEVICE=llvmpipe -e CRTBLAS_ALLOW_SOFT_DP4A=1 \
        "python:${1:-3.12}-slim" bash -euc '
        mkdir /src && cd /src && tar xf - --no-same-owner &&
        apt-get update -qq && apt-get install -qq -y --no-install-recommends mesa-vulkan-drivers libvulkan1 >/dev/null &&
        pip install -q --root-user-action=ignore --only-binary :all: /dist/crtblas-*-manylinux*.whl mpmath &&
        python tests/test_python.py &&
        crtblas-run -v python tests/test_numpy_shim.py 2>&1 | tee run.log && grep -q "Summary: offloaded=[1-9]" run.log'
