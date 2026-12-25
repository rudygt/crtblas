# End-to-End `crtblas-run` Data for Section 4c (RTX 4070 Ti SUPER)

Measured on native Ubuntu 22.04 (not WSL2), single GPU (GTX 1080 idle):

- **GPU:** `[0] NVIDIA GeForce RTX 4070 Ti SUPER`, `285.00 W`, NVIDIA driver `580.196.07`
- **Host / CPU:** Ryzen 7800X3D (16 threads, AVX-512 OpenBLAS)
- **Software:** `pyscf 2.15.1`, `numpy 2.2.6`, `scipy 1.15.3`, `crtblas-run` (`python/crtblas_run.py`) pointing at `build/libcrtblas.so` / `build/libcrtblas_shim.so`
- **Commit:** `710afd6` (`main`, post-`v0.2.0`)
- **Date:** 2026-12-25

## Files

| File | Contents |
| --- | --- |
| [`numpy_dsyrk.txt`](numpy_dsyrk.txt) | Unmodified NumPy `X.T @ X` (`6000×2000`, `8000×4000`, median of 7 runs) via `crtblas-run -d 4070 -v` (`accurate`) vs. CPU 16T OpenBLAS |
| [`si16_rpa_16t_vs_7t.txt`](si16_rpa_16t_vs_7t.txt) | Unmodified PySCF `KRPA(nw=40)` on 16-Si `gth-dzvp` (`1200×1200×5632`): CPU 16T, CPU 7T, `crtblas-run` 16T (`accurate` & `fast`) |
| [`si16_clock_profile.txt`](si16_clock_profile.txt) | Per-frequency `nvidia-smi` clock/pstate profile during 16-Si `gth-dzvp` `KRPA` with default `16T` OpenBLAS (shows `P0 → P3` downclocking) |
| [`si16_profile_and_dsyrk_acc.txt`](si16_profile_and_dsyrk_acc.txt) | `zgemm` vs. `ecorr_w` breakdown (CPU 16T, CPU 7T, `crtblas-run` 7T) plus NumPy `DSYRK` `rel_frob` accuracy vs. OpenBLAS |
| [`si16_7t_and_molopt.txt`](si16_7t_and_molopt.txt) | Unpatched `7T` `crtblas-run` runs for `gth-dzvp` (`accurate` & `fast`) and `gth-dzvp-molopt-sr` (`1600×1600×5632`, `accurate`) |
| [`standalone_zgemm_40x.txt`](standalone_zgemm_40x.txt) | Standalone `40× ZGEMM 1200×1200×5632` random matrices (`crtblas-run` vs. CPU 7T) |
| [`bench_si16_rpa.py`](bench_si16_rpa.py) | Benchmark script caching `KRHF` + `GDF` integrals so CPU and GPU measure the identical `KRPA` step |

## Notes

- All `accurate`-mode runs reported `safety_fallback=0` (`16/16` `DSYRK`, `40/40` `gth-dzvp` `ZGEMM`, `40/40` `gth-dzvp-molopt-sr` `ZGEMM`).
- `gemma` is not installed on this host, so the GEMMA row in `docs/benchmarks.md` 4c remains an estimate.
- `16-Si` `gth-dzvp` (`1200×1200×5632`) and `gth-dzvp-molopt-sr` (`1600×1600×5632`) differ slightly in shape from the `1344×1344×6144` single-product estimate previously listed in 4c.
