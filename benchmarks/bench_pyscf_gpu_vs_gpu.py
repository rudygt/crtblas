#!/usr/bin/env python3
"""
GPU-vs-GPU Real DF-MP2 Contraction Benchmark for crtblas.

Compares on the EXACT SAME consumer GPUs (RTX 4070 Ti SUPER, GTX 1080, AMD RADV iGPU)
plus 16-thread CPU OpenBLAS:
  1. NVIDIA cuBLAS 12 (cublasDgemm_v2) — vendor native FP64 BLAS (if available)
  2. Native Vulkan FP64 GEMM — portable native FP64 baseline
  3. crtblas Ozaki-II FP64 GEMM — INT8 Tensor Core / DP4A emulation

Uses real PySCF DF-MP2 3-center MO integral slices L_i^T @ L_j (producing the exact
(ia|jb) integral blocks) across our PAH benchmark ladder, reporting:
  - GPU-resident throughput (GFLOPS / TFLOPS)
  - Same-GPU speedup vs. NVIDIA cuBLAS 12 and vs. Vulkan Native FP64
  - Projected GPU-resident DF-MP2 contraction time (n_pairs * median_ms)
  - Exact matrix accuracy vs. CPU OpenBLAS (relative Frobenius error)
"""

import argparse
import ctypes
import glob
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_pyscf_qc import NAPHTHALENE, ANTHRACENE, CORONENE, OVALENE


class CrtblasTiming(ctypes.Structure):
    _fields_ = [
        ("split_ms", ctypes.c_double),
        ("gemm_ms", ctypes.c_double),
        ("reconstruct_ms", ctypes.c_double),
        ("total_gpu_ms", ctypes.c_double),
        ("total_wall_ms", ctypes.c_double),
        ("flags", ctypes.c_uint32),
        ("max_spread", ctypes.c_uint32),
    ]


class CrtblasDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("name", ctypes.c_char * 256),
        ("vendor_id", ctypes.c_uint32),
        ("device_type", ctypes.c_uint32),
        ("has_dp4a_signed", ctypes.c_int),
        ("has_dp4a_unsigned", ctypes.c_int),
        ("has_coop_matrix", ctypes.c_int),
        ("has_fp64", ctypes.c_int),
        ("has_int64", ctypes.c_int),
        ("subgroup_size", ctypes.c_uint32),
        ("max_shared_mem", ctypes.c_uint32),
    ]


def load_crtblas(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.crtblas_create.argtypes = [ctypes.c_char_p]
    lib.crtblas_create.restype = ctypes.c_void_p
    lib.crtblas_destroy.argtypes = [ctypes.c_void_p]
    lib.crtblas_device_info.argtypes = [ctypes.c_void_p]
    lib.crtblas_device_info.restype = ctypes.POINTER(CrtblasDeviceInfo)
    lib.crtblas_bench_resident.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(CrtblasTiming),
    ]
    lib.crtblas_bench_resident.restype = ctypes.c_int
    return lib


class CublasRunner:
    """Minimal ctypes wrapper around libcudart + libcublas for GPU-resident cublasDgemm_v2."""

    def __init__(self, cuda_pkgs_dir=None):
        self.available = False
        self.cudart = None
        self.cublas = None
        self.devices = []  # list of (cuda_idx, name)

        candidates_rt = []
        candidates_bl = []
        if cuda_pkgs_dir and os.path.isdir(cuda_pkgs_dir):
            candidates_rt += glob.glob(os.path.join(cuda_pkgs_dir, "**", "libcudart.so.12"), recursive=True)
            candidates_bl += glob.glob(os.path.join(cuda_pkgs_dir, "**", "libcublasLt.so.12"), recursive=True)
            candidates_bl += glob.glob(os.path.join(cuda_pkgs_dir, "**", "libcublas.so.12"), recursive=True)
        candidates_rt += ["libcudart.so.12", "libcudart.so"]
        candidates_bl += ["libcublas.so.12", "libcublas.so"]

        for p in candidates_rt:
            try:
                self.cudart = ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass
        if not self.cudart:
            return
        # Preload cublasLt if found alongside libcublas
        for p in candidates_bl:
            if "cublasLt" in p:
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        for p in candidates_bl:
            if "cublasLt" in p:
                continue
            try:
                self.cublas = ctypes.CDLL(p)
                break
            except OSError:
                pass
        if not self.cublas:
            return

        cnt = ctypes.c_int(0)
        if self.cudart.cudaGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return
        for i in range(cnt.value):
            prop = ctypes.create_string_buffer(4096)
            if self.cudart.cudaGetDeviceProperties(prop, i) == 0:
                self.devices.append((i, prop.value.decode("utf-8", errors="replace")))
        self.available = len(self.devices) > 0

    def find_device(self, spec):
        if not self.available:
            return None
        needle = spec.lower()
        for idx, name in self.devices:
            if needle in name.lower():
                return idx, name
        return None

    def bench_resident(self, cuda_idx, A, B, warmup=3, iters=10):
        rt = self.cudart
        bl = self.cublas
        assert rt.cudaSetDevice(cuda_idx) == 0

        M, K = A.shape
        N = B.shape[1]
        szA = A.nbytes
        szB = B.nbytes
        szC = M * N * 8

        dA = ctypes.c_void_p()
        dB = ctypes.c_void_p()
        dC = ctypes.c_void_p()
        assert rt.cudaMalloc(ctypes.byref(dA), ctypes.c_size_t(szA)) == 0
        assert rt.cudaMalloc(ctypes.byref(dB), ctypes.c_size_t(szB)) == 0
        assert rt.cudaMalloc(ctypes.byref(dC), ctypes.c_size_t(szC)) == 0

        # cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2
        assert rt.cudaMemcpy(dA, A.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(szA), 1) == 0
        assert rt.cudaMemcpy(dB, B.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(szB), 1) == 0

        handle = ctypes.c_void_p()
        assert bl.cublasCreate_v2(ctypes.byref(handle)) == 0

        ev_start = ctypes.c_void_p()
        ev_stop = ctypes.c_void_p()
        assert rt.cudaEventCreate(ctypes.byref(ev_start)) == 0
        assert rt.cudaEventCreate(ctypes.byref(ev_stop)) == 0

        alpha = ctypes.c_double(1.0)
        beta = ctypes.c_double(0.0)
        CUBLAS_OP_N = 0

        bl.cublasDgemm_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p, ctypes.c_int,
        ]
        rt.cudaEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p
        ]

        samples = []
        for it in range(warmup + iters):
            assert rt.cudaEventRecord(ev_start, ctypes.c_void_p(0)) == 0
            # Row-major C(M,N) = A(M,K) @ B(K,N)  <=>  Col-major C^T(N,M) = B^T(N,K) @ A^T(K,M)
            rc = bl.cublasDgemm_v2(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                ctypes.byref(alpha),
                dB, N,
                dA, K,
                ctypes.byref(beta),
                dC, N,
            )
            assert rc == 0, f"cublasDgemm_v2 failed: {rc}"
            assert rt.cudaEventRecord(ev_stop, ctypes.c_void_p(0)) == 0
            assert rt.cudaEventSynchronize(ev_stop) == 0
            ms = ctypes.c_float(0.0)
            assert rt.cudaEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop) == 0
            if it >= warmup:
                samples.append(float(ms.value))

        C_out = np.empty((M, N), dtype=np.float64)
        assert rt.cudaMemcpy(C_out.ctypes.data_as(ctypes.c_void_p), dC, ctypes.c_size_t(szC), 2) == 0

        rt.cudaEventDestroy(ev_start)
        rt.cudaEventDestroy(ev_stop)
        bl.cublasDestroy_v2(handle)
        rt.cudaFree(dA)
        rt.cudaFree(dB)
        rt.cudaFree(dC)

        samples.sort()
        mid = len(samples) // 2
        med = samples[mid] if len(samples) % 2 == 1 else 0.5 * (samples[mid - 1] + samples[mid])
        return med, C_out


def extract_real_dfmp2_tensors(name, atoms, basis, frozen):
    """Run PySCF DF-RHF and extract real 3-center MO integral slices L_i^T (nvir x naux)
    and L_j (naux x nvir) used in DF-MP2 (ia|jb) contractions."""
    from pyscf import gto, scf, lib as pyscf_lib

    mol = gto.M(atom=atoms, basis=basis, max_memory=16000, verbose=0)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-8
    mf.max_cycle = 40
    mf.run()

    mo_coeff = mf.mo_coeff
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    nocc_act = nocc - frozen
    co = np.ascontiguousarray(mo_coeff[:, frozen:nocc])
    cv = np.ascontiguousarray(mo_coeff[:, nocc:])
    nvir = cv.shape[1]

    auxmol = mf.with_df.auxmol
    naux = auxmol.nao
    L0 = np.empty((naux, nvir), dtype=np.float64)
    L1 = np.empty((naux, nvir), dtype=np.float64)
    p0 = 0
    for eri1 in mf.with_df.loop():
        nblk = eri1.shape[0]
        eri3 = pyscf_lib.unpack_tril(eri1)
        tmp0 = np.einsum("puv,u->pv", eri3, co[:, 0])
        tmp1 = np.einsum("puv,u->pv", eri3, co[:, 1])
        L0[p0:p0 + nblk] = tmp0 @ cv
        L1[p0:p0 + nblk] = tmp1 @ cv
        p0 += nblk

    A = np.ascontiguousarray(L0.T)  # (nvir, naux)
    B = np.ascontiguousarray(L1)    # (naux, nvir)
    n_pairs = nocc_act * (nocc_act + 1) // 2
    return {
        "name": name,
        "nao": mol.nao,
        "nocc_act": nocc_act,
        "nvir": nvir,
        "naux": naux,
        "n_pairs": n_pairs,
        "A": A,
        "B": B,
    }


def bench_cpu(A, B, warmup=2, iters=5):
    for _ in range(warmup):
        C = A @ B
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        C = A @ B
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2], C


def bench_vulkan(lib, dev_spec, A, B, warmup=3, iters=10):
    ctx = lib.crtblas_create(dev_spec.encode("utf-8"))
    if not ctx:
        return None
    info = lib.crtblas_device_info(ctx).contents
    dev_name = info.name.decode("utf-8", errors="replace")
    M, K = A.shape
    N = B.shape[1]
    C_oz = np.empty((M, N), dtype=np.float64)
    C_na = np.empty((M, N), dtype=np.float64)
    ms_oz = ctypes.c_double(0.0)
    ms_na = ctypes.c_double(0.0)
    t_oz = CrtblasTiming()
    t_na = CrtblasTiming()

    ptrA = A.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ptrB = B.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ptrOz = C_oz.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ptrNa = C_na.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    rc_oz = lib.crtblas_bench_resident(ctx, M, N, K, ptrA, ptrB, ptrOz, 0, warmup, iters,
                                       ctypes.byref(ms_oz), ctypes.byref(t_oz))
    rc_na = lib.crtblas_bench_resident(ctx, M, N, K, ptrA, ptrB, ptrNa, 1, warmup, iters,
                                       ctypes.byref(ms_na), ctypes.byref(t_na))
    lib.crtblas_destroy(ctx)
    if rc_oz != 0 or rc_na != 0:
        return None
    return {
        "name": dev_name,
        "coop": bool(info.has_coop_matrix),
        "oz_ms": ms_oz.value,
        "na_ms": ms_na.value,
        "C_oz": C_oz,
        "C_na": C_na,
    }


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="GPU-vs-GPU Real PySCF DF-MP2 Contraction Benchmark")
    ap.add_argument("--devices", nargs="+", default=["4070", "1080", "radv"],
                    help="Vulkan devices to benchmark")
    ap.add_argument("--lib", default=os.path.join(repo_root, "build", "libcrtblas.so"))
    ap.add_argument("--cuda-pkgs", default=os.path.join(repo_root, "third_party", "cuda-pkgs"))
    args = ap.parse_args()

    lib = load_crtblas(args.lib)
    cublas = CublasRunner(args.cuda_pkgs)
    if cublas.available:
        print("cuBLAS 12 available on:", cublas.devices, flush=True)
    else:
        print("cuBLAS not available; comparing Vulkan Native FP64 vs crtblas Ozaki-II.", flush=True)

    cases = [
        ("Naphthalene/cc-pVQZ", NAPHTHALENE, "cc-pvqz", 10),
        ("Coronene/def2-TZVP",  CORONENE,    "def2-tzvp", 24),
        ("Anthracene/cc-pVQZ",  ANTHRACENE,  "cc-pvqz", 14),
        ("Ovalene/def2-TZVP",   OVALENE,     "def2-tzvp", 32),
    ]

    print("Extracting real PySCF DF-MP2 3-center MO integral slices L_i^T @ L_j...", flush=True)
    for cname, atoms, basis, frozen in cases:
        d = extract_real_dfmp2_tensors(cname, atoms, basis, frozen)
        A, B = d["A"], d["B"]
        M, K = A.shape
        N = B.shape[1]
        gflops_per_call = 2.0 * M * N * K * 1e-9
        total_tflops = gflops_per_call * d["n_pairs"] * 1e-3

        cpu_ms, C_cpu = bench_cpu(A, B)
        cpu_gf = gflops_per_call / (cpu_ms * 1e-3)
        cpu_proj_s = d["n_pairs"] * cpu_ms * 1e-3
        norm_ref = np.linalg.norm(C_cpu)

        print(f"\n=== {cname} (nao={d['nao']}, L_i^T @ L_j = {M}x{N}x{K}, "
              f"{d['n_pairs']} pairs = {total_tflops:.2f} TFLOPs) ===", flush=True)
        print(f"  {'Backend':<42} {'ms/call':>8} {'GFLOPS':>8} {'Proj(s)':>8} {'vs cuBLAS':>10} {'vs VkFP64':>10} {'vs CPU':>8} {'RelFrobErr':>11}")
        print(f"  {'CPU OpenBLAS (16T AVX-512)':<42} {cpu_ms:8.3f} {cpu_gf:8.1f} {cpu_proj_s:8.2f} {'-':>10} {'-':>10} {'1.00x':>8} {'ref':>11}")

        for dev in args.devices:
            iters = 4 if dev.lower() == "radv" else 10
            warmup = 1 if dev.lower() == "radv" else 3
            r = bench_vulkan(lib, dev, A, B, warmup=warmup, iters=iters)
            if not r:
                continue
            short = r["name"].replace("NVIDIA GeForce ", "").replace("AMD Unknown ", "AMD ")
            mode_tag = "Ozaki-II CoopMat" if r["coop"] else "Ozaki-II DP4A"

            cb_ms = None
            cb_match = cublas.find_device(dev)
            if cb_match is not None:
                cidx, _ = cb_match
                cb_ms, C_cb = cublas.bench_resident(cidx, A, B, warmup=warmup, iters=iters)
                cb_gf = gflops_per_call / (cb_ms * 1e-3)
                cb_proj_s = d["n_pairs"] * cb_ms * 1e-3
                err_cb = np.linalg.norm(C_cb - C_cpu) / norm_ref
                print(f"  {short + ' (cuBLAS 12 FP64)':<42} {cb_ms:8.3f} {cb_gf:8.1f} {cb_proj_s:8.2f} {'1.00x':>10} {'-':>10} {cpu_ms / cb_ms:7.2f}x {err_cb:11.2e}")

            na_gf = gflops_per_call / (r["na_ms"] * 1e-3)
            oz_gf = gflops_per_call / (r["oz_ms"] * 1e-3)
            na_proj_s = d["n_pairs"] * r["na_ms"] * 1e-3
            oz_proj_s = d["n_pairs"] * r["oz_ms"] * 1e-3
            err_na = np.linalg.norm(r["C_na"] - C_cpu) / norm_ref
            err_oz = np.linalg.norm(r["C_oz"] - C_cpu) / norm_ref

            vs_cb_na = f"{cb_ms / r['na_ms']:9.2f}x" if cb_ms else f"{'-':>10}"
            vs_cb_oz = f"{cb_ms / r['oz_ms']:9.2f}x" if cb_ms else f"{'-':>10}"
            print(f"  {short + ' (Vulkan Native FP64)':<42} {r['na_ms']:8.3f} {na_gf:8.1f} {na_proj_s:8.2f} {vs_cb_na} {'1.00x':>10} {cpu_ms / r['na_ms']:7.2f}x {err_na:11.2e}")
            print(f"  {short + ' (' + mode_tag + ')':<42} {r['oz_ms']:8.3f} {oz_gf:8.1f} {oz_proj_s:8.2f} {vs_cb_oz} {r['na_ms'] / r['oz_ms']:9.2f}x {cpu_ms / r['oz_ms']:7.2f}x {err_oz:11.2e}", flush=True)


if __name__ == "__main__":
    main()
