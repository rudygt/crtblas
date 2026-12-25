# Raw GTX 1080 Benchmark Data (`main` commit `710afd6`)

Captured sequentially on a single GPU (RTX 4070 Ti SUPER idle):

- **GPU:** `[1] NVIDIA GeForce GTX 1080`, `8192 MiB`, `DP4A=1`, `CoopMat=0`, `Subgrp=32`
- **Power limit:** `150.00 W` (verified via `nvidia-smi` before and after)
- **Driver:** NVIDIA `580.196.07`
- **OS / Host:** Ubuntu 22.04, Ryzen 7800X3D (16 threads, AVX-512)
- **Commit:** `710afd6` (`main`, post-`v0.2.0`)
- **Date:** 2026-12-25

## Files

| File | Command |
| --- | --- |
| [`cpp_tests.txt`](cpp_tests.txt) | `CRTBLAS_DEVICE=1080` `./build/test_edge_cases 1080`, `test_buffers 1080`, `test_split 1080`, `test_zgemm 1080` |
| [`accuracy_report.txt`](accuracy_report.txt) | `CRTBLAS_DEVICE=1080 python3 tests/accuracy_report.py 1080` |
| [`core_dgemm_qgemm_zgemm.txt`](core_dgemm_qgemm_zgemm.txt) | `./build/test_crtblas --bench 1080 7 512 1024 2048 4096`; `./build/test_qgemm --bench 1080 7 256 512 1024 2048 4096`; `./build/test_zgemm --bench 1080 5 512 1024 2048 4096` |
| [`v020_features.txt`](v020_features.txt) | `./bench_1080_v02 1080` (source in [`bench_1080_v02.cpp`](bench_1080_v02.cpp)) |
| [`eigen_cpu4c_pyscf.txt`](eigen_cpu4c_pyscf.txt) | `./build/fp128_eigen --device 1080 bench 1024 2048`; `./build/fp128_eigen --device 1080 tunnel`; 16T NumPy baselines for the 4c shapes; `python3 benchmarks/bench_pyscf_gpu_vs_gpu.py --devices 1080` |
| [`bench_1080_v02.cpp`](bench_1080_v02.cpp) | Scratch C++ harness compiled with `g++ -O3 -std=c++17 -Iinclude bench_1080_v02.cpp -Lbuild -Wl,-rpath,$PWD/build -lcrtblas` |

## Notes

- In [`v020_features.txt`](v020_features.txt), `DSYRK` reports both symmetric FLOPs (`N²·K`, `sym=`) and equivalent full `DGEMM` FLOPs (`2·N²·K`, `dgemm_eq=`).
- `flags=0x2` is `CRTBLAS_FLAG_SPREAD` without `CRTBLAS_FLAG_INACCURATE` (`0x8`), showing the new result-checking `ACCURATE` mode accepting the product. `flags=0x6` is `CRTBLAS_FLAG_SPREAD | CRTBLAS_FLAG_TRUNCATED` (also accepted with `rc=0`).
- `bench_pyscf_gpu_vs_gpu.py` uses `CRTBLAS_ACCURACY=fast` and reports cuBLAS 12.9 (`cublasDgemm_v2`) alongside Vulkan Native FP64 and 16T AVX-512 OpenBLAS.
