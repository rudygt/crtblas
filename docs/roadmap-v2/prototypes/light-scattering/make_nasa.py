#!/usr/bin/env python3
"""Turns NASA's T-matrix programs into command line tools. Only the input and the output of the main program change.

  make_nasa.py <folder with NASA's files> <output folder> <gfortran>

It needs amplq.lp.f, lpq.f, amplq.par.f, ampld.lp.f, lpd.f and ampld.par.f from
https://www.giss.nasa.gov/staff/mmishchenko/tmatrix/ and builds amplq (FP128) and ampld (FP64):

  amplq <size> <axis ratio> <refractive index> <accuracy> <NDGS> [<order>]

Sizes and units are the same as in spheroid.jl. NDGS sets the number of points: spheroid.jl needs twice the NGAUSS that
this program prints. Without an order, it looks for one that reaches the accuracy. It needs a large stack:
ulimit -s unlimited

amplq_original and ampld_original are NASA's programs with their own example. They write to a file named test.
"""

import pathlib
import subprocess
import sys

source, target, fortran = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
target.mkdir(parents=True, exist_ok=True)


def replace(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


def between(text, start, end, new):
    assert text.count(start) == 1 and text.count(end) == 1, (text.count(start), text.count(end), start, end)
    return text[: text.index(start)] + new + text[text.index(end) :]


for name in ("amplq", "ampld"):
    t = (source / f"{name}.lp.f").read_text()
    t = t[t.index("\nC") + 1 :]  # the file begins with a sample result, which is not Fortran
    t = t.replace("CHECK=',Q10.3)", "CHECK=',E10.3)")  # gfortran has no Q format
    original = t
    t = replace(t, "      OPEN (6,FILE='test')\n", "")
    inputs = t[t.index("      AXI=10") : t.index("      NDGS=2\n") + len("      NDGS=2\n")]
    t = replace(t, inputs, """      CALL SYSTEM_CLOCK(ICLK0,ICLKR)
      CALL GETARG(1,ARG)
      READ (ARG,*) AXI
      CALL GETARG(2,ARG)
      READ (ARG,*) EPS
      CALL GETARG(3,ARG)
      READ (ARG,*) MRR
      CALL GETARG(4,ARG)
      READ (ARG,*) DDELT
      CALL GETARG(5,ARG)
      READ (ARG,*) NDGS
      IORDER=0
      IF (IARGC().GE.6) THEN
        CALL GETARG(6,ARG)
        READ (ARG,*) IORDER
      ENDIF
      RAT=1D0
      LAM=DACOS(-1D0)*2D0
      MRI=0D0
      NP=-1
""")
    t = replace(t, "      COMMON /CHOICE/ ICHOICE\n \nC  OPEN FILES", """      COMMON /CHOICE/ ICHOICE
      CHARACTER*40 ARG
      INTEGER*8 ICLK0,ICLK1,ICLK2,ICLKR
C  OPEN FILES""")
    t = replace(t, "      INM1=MAX0(4,IXXX)\n", "      INM1=MAX0(4,IXXX)\n      IF (IORDER.GT.0) INM1=IORDER\n")
    t = replace(t, "  155 CONTINUE\n      QSCA=0D0\n", "  155 CONTINUE\n      CALL SYSTEM_CLOCK(ICLK1)\n      QSCA=0D0\n")
    old = t[t.index("      ALPHA=145D0") : t.index("C  AMPLITUDE MATRIX [Eqs. (2)-(4) of Ref. 6]")]
    t = replace(t, old, "      ALPHA=0D0\n      BETA=0D0\n      THET0=90D0\n      THET=90D0\n      PHI0=0D0\n      PHI=0D0\n")
    t = between(t, "C  PHASE MATRIX [Eqs. (13)-(29) of Ref. 6]", "      ITIME=MCLOCK()", """      CALL SYSTEM_CLOCK(ICLK2)
      PRINT 9200,NMAX,NGAUSS,2D0*DACOS(-1D0)*QSCA,DABS(QSCA+QEXT)/DABS(QEXT)
      PRINT 9201,S11,S22
      PRINT 9202,DFLOAT(ICLK1-ICLK0)/ICLKR,DFLOAT(ICLK2-ICLK1)/ICLKR
 9200 FORMAT('NMAX ',I3,', NGAUSS ',I3,'. Scattered: ',G16.10,
     &       ' differs from removed light by ',E7.1)
 9201 FORMAT('S_vv ',F10.3,SP,F10.3,'i, S_hh ',S,F10.3,SP,F10.3,'i')
 9202 FORMAT('Search for the order',F9.2,' s, T-matrix',F9.2,' s')
      STOP
      END
CUT
""")
    t = t[: t.index("CUT\n")] + t[t.index("C********************************************************************\n", t.index("CUT\n")) :]
    (target / f"{name}.f").write_text(t)
    (target / f"{name}_original.f").write_text(original)
    (target / f"{name}.par.f").write_text((source / f"{name}.par.f").read_text())
    lapack = {"amplq": "lpq.f", "ampld": "lpd.f"}[name]
    (target / lapack).write_text((source / lapack).read_text())
    # gfortran has no functions for FP128 with names like QSQRT, but its ordinary ones accept FP128
    names = dict(QSQRT="SQRT", QCOS="COS", QSIN="SIN", QARCOS="ACOS", QACOS="ACOS", QATAN="ATAN", QABS="ABS",
                 qabs="ABS", QSINH="SINH", QCOSH="COSH", QIMAG="AIMAG", QCONJG="CONJG", QMAX1="MAX")
    flags = [f"-D{a}={b}" for a, b in names.items()] + ["-DQFLOAT(x)=REAL(x,16)", "-DQCMPLX(x,y)=CMPLX(x,y,16)"]
    for program in (name, f"{name}_original"):
        options = "-O3 -march=native -std=legacy -w -cpp -ffixed-line-length-none -fno-automatic".split()
        options += flags if name == "amplq" else []
        subprocess.run([fortran, *options, f"{program}.f", lapack, "-o", program], cwd=target, check=True)
        print("built", program)
