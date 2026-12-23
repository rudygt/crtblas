#!/usr/bin/env python3
"""
Reproducible Quantum Chemistry Benchmark Suite for crtblas (PySCF).

Runs unmodified PySCF calculations (DF-RHF, DF-MP2, CCSD, CCSD(T)) comparing:
  - CPU BLAS baseline (OpenBLAS / NumPy)
  - crtblas Vulkan Ozaki-II FP64 via LD_PRELOAD=build/libcrtblas_shim.so

Reports wall time per stage, total Hartree energies, absolute energy differences
(in Hartrees and kcal/mol vs. chemical accuracy = 1.6 mHa = 1.0 kcal/mol),
and offloaded DGEMM call counts / fallback behavior.

Example usage:
  # Single workload directly (CPU baseline):
  python3 benchmarks/bench_pyscf_qc.py --run coronene_tz

  # Single workload with crtblas:
  LD_PRELOAD=build/libcrtblas_shim.so CRTBLAS_DEVICE=4070 CRTBLAS_ACCURACY=fast \
      python3 benchmarks/bench_pyscf_qc.py --run coronene_tz

  # Automated head-to-head comparison harness (CPU vs crtblas):
  python3 benchmarks/bench_pyscf_qc.py --compare coronene_tz --device 4070 --accuracy fast
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time


HA_TO_KCAL = 627.5094740631


def pah_from_ring_centers(ring_coords, cc_bond=1.42, ch_bond=1.09):
    """Build exact planar polycyclic aromatic hydrocarbon (PAH) geometry from
    honeycomb axial ring coordinates (q, r)."""
    a = math.sqrt(3.0) * cc_bond
    verts = []

    def find_or_add(x, y):
        for i, (vx, vy) in enumerate(verts):
            if math.hypot(vx - x, vy - y) < 1e-4:
                return i
        verts.append((x, y))
        return len(verts) - 1

    adj = {}
    for q, r in ring_coords:
        cx = a * (q + 0.5 * r)
        cy = a * (0.5 * math.sqrt(3.0) * r)
        ring_ids = []
        for k in range(6):
            ang = math.radians(60 * k + 30)
            vx = cx + cc_bond * math.cos(ang)
            vy = cy + cc_bond * math.sin(ang)
            ring_ids.append(find_or_add(vx, vy))
        for k in range(6):
            u, v = ring_ids[k], ring_ids[(k + 1) % 6]
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    atoms = [("C", (x, y, 0.0)) for x, y in verts]
    for i, (x, y) in enumerate(verts):
        nbrs = list(adj[i])
        if len(nbrs) == 2:
            nx = (verts[nbrs[0]][0] + verts[nbrs[1]][0]) * 0.5
            ny = (verts[nbrs[0]][1] + verts[nbrs[1]][1]) * 0.5
            dx, dy = x - nx, y - ny
            norm = math.hypot(dx, dy)
            atoms.append(("H", (x + ch_bond * dx / norm, y + ch_bond * dy / norm, 0.0)))
    return atoms


BENZENE = pah_from_ring_centers([(0, 0)], cc_bond=1.397, ch_bond=1.084)
NAPHTHALENE = pah_from_ring_centers([(0, 0), (1, 0)])
ANTHRACENE = pah_from_ring_centers([(0, 0), (1, 0), (2, 0)])
# Coronene (C24H12): 7 rings (2-3-2)
CORONENE = pah_from_ring_centers([
    (0, 0), (1, 0), (-1, 0),
    (0, 1), (-1, 1),
    (0, -1), (1, -1),
])
# Ovalene (C32H14): 10 rings (3-4-3)
OVALENE = pah_from_ring_centers([
    (-1, 0), (0, 0), (1, 0), (2, 0),
    (-1, 1), (0, 1), (1, 1),
    (0, -1), (1, -1), (2, -1),
])


WORKLOADS = {
    "naphthalene_qz": {
        "desc": "Naphthalene (C10H8) / cc-pVQZ — DF-RHF + DF-MP2",
        "atoms": NAPHTHALENE,
        "basis": "cc-pvqz",
        "method": "df_mp2",
        "frozen": 10,
    },
    "anthracene_qz": {
        "desc": "Anthracene (C14H10) / cc-pVQZ — DF-RHF + DF-MP2",
        "atoms": ANTHRACENE,
        "basis": "cc-pvqz",
        "method": "df_mp2",
        "frozen": 14,
    },
    "coronene_tz": {
        "desc": "Coronene (C24H12) / def2-TZVP — DF-RHF + DF-MP2",
        "atoms": CORONENE,
        "basis": "def2-tzvp",
        "method": "df_mp2",
        "frozen": 24,
    },
    "ovalene_tz": {
        "desc": "Ovalene (C32H14) / def2-TZVP — DF-RHF + DF-MP2",
        "atoms": OVALENE,
        "basis": "def2-tzvp",
        "method": "df_mp2",
        "frozen": 32,
    },
    "naphthalene_dz_ccsdt": {
        "desc": "Naphthalene (C10H8) / cc-pVDZ — DF-RHF + CCSD(T)",
        "atoms": NAPHTHALENE,
        "basis": "cc-pvdz",
        "method": "ccsdt",
        "frozen": 10,
    },
    "benzene_tz_dfccsd": {
        "desc": "Benzene (C6H6) / cc-pVTZ — DF-RHF + DF-CCSD",
        "atoms": BENZENE,
        "basis": "cc-pvtz",
        "method": "df_ccsd",
        "frozen": 6,
    },
}


def run_workload(name, max_memory=16000):
    from pyscf import gto, scf, mp, cc

    spec = WORKLOADS[name]
    mol = gto.M(atom=spec["atoms"], basis=spec["basis"], max_memory=max_memory, verbose=0)
    res = {
        "workload": name,
        "desc": spec["desc"],
        "natm": mol.natm,
        "nao": mol.nao,
        "nelec": list(mol.nelec),
        "stages": {},
    }

    t0 = time.perf_counter()
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-10
    mf.run()
    t1 = time.perf_counter()
    res["stages"]["df_rhf"] = {
        "energy_ha": float(mf.e_tot),
        "time_s": t1 - t0,
        "converged": bool(mf.converged),
    }

    method = spec["method"]
    if method == "df_mp2":
        mymp = mp.MP2(mf, frozen=spec["frozen"]).density_fit()
        mymp.kernel(with_t2=False)
        t2 = time.perf_counter()
        res["stages"]["df_mp2"] = {
            "energy_ha": float(mymp.e_tot),
            "e_corr_ha": float(mymp.e_corr),
            "time_s": t2 - t1,
        }
    elif method == "df_ccsd":
        mycc = cc.CCSD(mf, frozen=spec["frozen"]).density_fit()
        mycc.max_cycle = 40
        mycc.run()
        t2 = time.perf_counter()
        res["stages"]["df_ccsd"] = {
            "energy_ha": float(mycc.e_tot),
            "e_corr_ha": float(mycc.e_corr),
            "time_s": t2 - t1,
            "converged": bool(mycc.converged),
        }
    elif method == "ccsdt":
        mycc = cc.CCSD(mf, frozen=spec["frozen"])
        mycc.max_cycle = 40
        mycc.run()
        t2 = time.perf_counter()
        res["stages"]["ccsd"] = {
            "energy_ha": float(mycc.e_tot),
            "e_corr_ha": float(mycc.e_corr),
            "time_s": t2 - t1,
            "converged": bool(mycc.converged),
        }
        et = float(mycc.ccsd_t())
        t3 = time.perf_counter()
        res["stages"]["ccsd_t"] = {
            "energy_ha": float(mycc.e_tot + et),
            "e_t_ha": et,
            "time_s": t3 - t2,
        }
        t2 = t3

    res["total_time_s"] = t2 - t0
    print("RESULT_JSON:" + json.dumps(res), flush=True)
    return res


def parse_result(stdout, stderr):
    res = None
    for line in stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            res = json.loads(line[len("RESULT_JSON:"):])
    summary = {}
    for line in stderr.splitlines():
        m = re.search(
            r"Summary:\s*offloaded=(\d+)\s*\(([\d.]+)\s*GFLOPs\),\s*cpu_small=(\d+),\s*safety_fallback=(\d+)",
            line,
        )
        if m:
            summary = {
                "offloaded": int(m.group(1)),
                "offloaded_gflops": float(m.group(2)),
                "cpu_small": int(m.group(3)),
                "safety_fallback": int(m.group(4)),
            }
    return res, summary


def run_compare(name, device, accuracy, shim_path, min_ai=None):
    base_env = os.environ.copy()
    base_env.pop("LD_PRELOAD", None)

    print(f"=== [{name}] {WORKLOADS[name]['desc']} ===", flush=True)
    print("  Running CPU BLAS baseline...", flush=True)
    p_cpu = subprocess.run(
        [sys.executable, __file__, "--run", name],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    cpu_res, _ = parse_result(p_cpu.stdout, p_cpu.stderr)

    gpu_env = base_env.copy()
    gpu_env["LD_PRELOAD"] = os.path.abspath(shim_path)
    gpu_env["CRTBLAS_ACCURACY"] = accuracy
    gpu_env["CRTBLAS_VERBOSE"] = "1"
    if device:
        gpu_env["CRTBLAS_DEVICE"] = device
    if min_ai is not None:
        gpu_env["CRTBLAS_MIN_AI"] = str(min_ai)

    print(f"  Running crtblas (device={device or 'auto'}, accuracy={accuracy})...", flush=True)
    p_gpu = subprocess.run(
        [sys.executable, __file__, "--run", name],
        env=gpu_env,
        capture_output=True,
        text=True,
        check=True,
    )
    gpu_res, shim_stats = parse_result(p_gpu.stdout, p_gpu.stderr)

    print(f"  System: natm={cpu_res['natm']} nao={cpu_res['nao']} nelec={tuple(cpu_res['nelec'])}")
    for stage, cv in cpu_res["stages"].items():
        gv = gpu_res["stages"][stage]
        sp = cv["time_s"] / gv["time_s"] if gv["time_s"] > 0 else 0.0
        de = abs(cv["energy_ha"] - gv["energy_ha"])
        print(
            f"    {stage:8s}: CPU={cv['time_s']:7.3f}s  GPU={gv['time_s']:7.3f}s  "
            f"speedup={sp:5.2f}x  |dE|={de:.2e} Ha ({de * HA_TO_KCAL:.2e} kcal/mol)"
        )
    tot_sp = cpu_res["total_time_s"] / gpu_res["total_time_s"]
    print(
        f"    {'TOTAL':8s}: CPU={cpu_res['total_time_s']:7.3f}s  GPU={gpu_res['total_time_s']:7.3f}s  "
        f"speedup={tot_sp:5.2f}x"
    )
    if shim_stats:
        print(
            f"    crtblas : offloaded={shim_stats['offloaded']} ({shim_stats['offloaded_gflops']:.2f} GFLOPs), "
            f"cpu_small={shim_stats['cpu_small']}, fallback={shim_stats['safety_fallback']}"
        )
    print(flush=True)


def main():
    ap = argparse.ArgumentParser(description="PySCF Quantum Chemistry Benchmark for crtblas")
    ap.add_argument("--list", action="store_true", help="List available workloads")
    ap.add_argument("--run", choices=list(WORKLOADS.keys()), help="Run a single workload in current env")
    ap.add_argument("--compare", nargs="+", choices=list(WORKLOADS.keys()), help="Compare CPU vs crtblas")
    ap.add_argument("--device", default="", help="CRTBLAS_DEVICE (e.g. 4070, 1080, 0)")
    ap.add_argument("--accuracy", default="fast", choices=["fast", "accurate", "strict"])
    ap.add_argument("--min-ai", type=float, default=None, help="Optional CRTBLAS_MIN_AI override")
    ap.add_argument(
        "--shim",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "libcrtblas_shim.so"),
        help="Path to libcrtblas_shim.so",
    )
    args = ap.parse_args()

    if args.list:
        for k, v in WORKLOADS.items():
            nc = sum(1 for a, _ in v["atoms"] if a == "C")
            nh = sum(1 for a, _ in v["atoms"] if a == "H")
            print(f"  {k:22s}  C{nc}H{nh:<3d}  {v['desc']}")
        return

    if args.run:
        run_workload(args.run)
        return

    if args.compare:
        for w in args.compare:
            run_compare(w, args.device, args.accuracy, args.shim, args.min_ai)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
