#!/usr/bin/env python3
"""
End-to-end PySCF periodic crystal RPA benchmark (16 Si atoms, supercell 2x2x2, nw=40)
comparing stock CPU OpenBLAS vs unmodified PySCF launched under `crtblas-run` on RTX 4070 Ti SUPER.

Caches the converged KRHF + GDF integrals to a temp file so both CPU and GPU runs
start from the exact same SCF solution and measure the identical RPA step (plus total E2E).
"""
import argparse
import os
import sys
import time
import numpy as np
from pyscf.pbc import gto, scf, df, tools
from pyscf.pbc.gw import krpa

def build_si16(basis="gth-dzvp"):
    cell = gto.Cell()
    cell.build(
        unit="B",
        a=[[0, 5.13, 5.13], [5.13, 0, 5.13], [5.13, 5.13, 0]],
        atom="Si 0 0 0; Si 2.565 2.565 2.565",
        basis=basis,
        pseudo="gth-pade",
        verbose=0,
    )
    sup = tools.super_cell(cell, [2, 2, 2])
    sup.verbose = 0
    return sup

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", default="gth-dzvp")
    ap.add_argument("--nw", type=int, default=40)
    ap.add_argument("--cache", default="/tmp/si16_krhf_cache.npz")
    ap.add_argument("--cderi", default="/tmp/si16_cderi.h5")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--kmesh", type=int, nargs=3, default=[1, 1, 1])
    args = ap.parse_args()

    sup = build_si16(args.basis)
    kpts = sup.make_kpts(args.kmesh)
    mydf = df.GDF(sup, kpts)
    mydf._cderi_to_save = args.cderi
    mydf.verbose = 0

    if args.prep or not (os.path.exists(args.cache) and os.path.exists(args.cderi)):
        t0 = time.perf_counter()
        print(f"Building GDF + running KRHF for 16-Si ({args.basis}, nao={sup.nao}, kmesh={args.kmesh})...", flush=True)
        mydf.build()
        mf = scf.KRHF(sup, kpts).density_fit()
        mf.with_df = mydf
        mf.verbose = 0
        e_hf = mf.kernel()
        np.savez(args.cache, mo_energy=mf.mo_energy, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_hf=e_hf)
        print(f"Prep done in {time.perf_counter() - t0:.2f}s (e_hf={e_hf:.12f})", flush=True)
        if args.prep:
            return

    mydf._cderi = args.cderi
    data = np.load(args.cache, allow_pickle=True)
    mf = scf.KRHF(sup, kpts).density_fit()
    mf.with_df = mydf
    mf.mo_energy = data["mo_energy"]
    mf.mo_coeff = data["mo_coeff"]
    mf.mo_occ = data["mo_occ"]
    mf.verbose = 0
    e_hf = float(data["e_hf"])

    rpa = krpa.KRPA(mf)
    rpa.verbose = 0
    nocc = int(np.sum(np.asarray(mf.mo_occ[0]) > 1.0))
    nmo = mf.mo_coeff[0].shape[1]
    print(f"Running KRPA (16-Si {args.basis}, nao={sup.nao}, nocc={nocc}, nvir={nmo-nocc}, nocc*nvir={nocc*(nmo-nocc)}, nw={args.nw})...", flush=True)
    t0 = time.perf_counter()
    e_tot, e_exx, e_corr = rpa.kernel(nw=args.nw, with_e_hf=e_hf)
    dt = time.perf_counter() - t0
    print(f"RESULT: time={dt:.3f}s e_corr={e_corr:.12f} e_tot={e_tot:.12f}", flush=True)

if __name__ == "__main__":
    main()
