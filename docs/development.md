# Development

## Build

Requires a Vulkan 1.3 driver, Vulkan headers (`libvulkan-dev`), `glslangValidator` (`glslang-tools`), `g++` (with `libquadmath` for `test_qgemm`), and `python3`.

```bash
make -j
```

Build outputs in `build/`:
- `build/libcrtblas.so` — Core C-API Vulkan Ozaki-II library (`crtblas_dgemm`, `crtblas_dsyrk`, `crtblas_zgemm`, `crtblas_qgemm`, and GPU-resident `crtblas_buf_*` / `*_dev`, SPIR-V shaders embedded).
- `build/libflexiblas_hook_crtblas.so` / `build/libflexiblas_hook_crtblas64.so` — Official FlexiBLAS 3.x hook plugins (LP64 & ILP64, zero build-time FlexiBLAS header dependency).
- `build/libcrtblas_shim.so` — Drop-in `LD_PRELOAD` BLAS interceptor (LP64 & ILP64).
- `build/test_crtblas` — Device lister, FP64 verifier, and multi-GPU FP64 benchmark CLI.
- `build/test_edge_cases` — Adversarial FP64 edge-case suite (partial tiles, strides/canaries, subnormals, limit guard, accuracy modes).
- `build/test_coopmat` — Compares the `VK_KHR_cooperative_matrix` path with the DP4A path, bit by bit. Skipped if the driver offers no suitable matrix size.
- `build/test_buffers` — GPU-resident buffer & `crtblas_dgemm_dev` / `crtblas_qgemm_dev` verification suite.
- `build/test_split` — Checks that products too large for the GPU, which run in blocks, give the same bits as in one piece. It sets `CRTBLAS_MAX_BUFFER_MB`, which lowers the buffer limit so that small products are split, and `CRTBLAS_NARROW_STRIPS`, the smallest number of tiles in a strip, which runs the `INT8` step in many parts, as for products larger than the GPU cache. Also tests `crtblas_dsyrk`, and `crtblas_dgemm` with the same matrix as `A` and `B`.
- `build/test_transfers` — Checks products of large host matrices, which are written directly into GPU memory or transferred in pieces. Both ways must give the same bits as small tiles, and a refused product must leave `C` unchanged.
- `build/test_verify` — Checks `crtblas_set_verify`: correct products must pass with the same bits, and wrong sums, which the test writes into GPU memory, must be found: always by the full check, mostly by the fast one.
- `build/test_zgemm` — Complex FP64 (`ZGEMM`) verifier and benchmark CLI.
- `build/test_qgemm` — FP128 (`binary128`) edge-case verifier and GPU vs. multi-threaded CPU `__float128` benchmark CLI.
- `build/fp128_eigen` — `FP128` symmetric eigensolver example. Not built by default: run `make build/fp128_eigen` (needs LAPACK, e.g. `liblapack-dev`, or set `LAPACK_LIBS`).

## Test and benchmark

`make check` runs the edge-case, bit-exactness, accuracy, shim, fork-safety, eigensolver, Python package and Julia package tests. It needs NumPy but no GPU (the eigensolver test also needs LAPACK, the Python package test `uv`, or `numpy-quaddtype` and `mpmath`, and the Julia package test Julia; each is skipped without it): by default it uses Mesa's CPU Vulkan driver (`llvmpipe`, from `mesa-vulkan-drivers`), which covers the DP4A path but not cooperative matrices.

```bash
make -j check                      # CPU Vulkan driver
make -j check CHECK_DEVICE=4070    # real GPU, including the matrix-unit path
make check-flexiblas FLEXIBLAS_LIBDIR=/usr/lib64   # live hook test; needs FlexiBLAS 3.x
make check-web                     # browser engine in web/; needs Node.js and npm
```

Per-device verification and benchmarks:

```bash
./build/test_crtblas --list
python3 tests/verify_all_gpus.py 4070 1080 radv
python3 tests/verify_f128_all_gpus.py 4070 1080 radv
./build/test_edge_cases 4070
./build/test_buffers 4070
./build/test_zgemm 4070
./build/test_zgemm --bench 4070 5 512 1024 2048 4096
./build/test_qgemm --bench 4070 7 128 256 512 1024 2048 4096
./build/test_crtblas --bench 4070 7 128 512 1024 2048 4096
./build/fp128_eigen --device 4070 tunnel      # double-well example
./build/fp128_eigen --device 4070 bench 1024 2048 4096
# Quantum Chemistry (requires PySCF; optional nvidia-cublas-cu12 for cuBLAS comparison):
python3 benchmarks/bench_pyscf_qc.py --compare naphthalene_qz anthracene_qz coronene_tz ovalene_tz --device 4070 --accuracy fast
python3 benchmarks/bench_pyscf_gpu_vs_gpu.py --devices 4070 1080 radv
# Linear systems in Python (requires python-flint, mpmath and gmpy2):
python3 benchmarks/bench_solve.py 1080 crtblas,flint,mpmath 100,200
```
