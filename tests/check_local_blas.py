"""A locally loaded BLAS can live under a directory whose name contains libcrtblas."""

import ctypes as ct
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix="libcrtblas-") as directory:
    path = Path(directory) / "libfake_blas.so"
    path.symlink_to(Path(__file__).resolve().parents[1] / "build" / path.name)
    # Like a NumPy wheel, this library is invisible to dlsym(RTLD_NEXT, ...).
    blas = ct.CDLL(str(path), mode=ct.RTLD_LOCAL)
    n, info = ct.c_int(1), ct.c_int(-1)
    dpotrf = ct.CDLL(None).dpotrf_
    dpotrf.restype = None
    dpotrf(b"L", ct.byref(n), ct.byref(ct.c_double(1)), ct.byref(n), ct.byref(info), ct.c_size_t(1))
    assert info.value == 0
    print("PASS shim finds a local BLAS under a libcrtblas directory")
