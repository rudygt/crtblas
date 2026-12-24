"""Fast FP128 (quad precision) and FP64 matrix products and eigenvalues on consumer GPUs.

FP128 arrays use the dtype ``crtblas.quad``, which is ``numpy_quaddtype.QuadPrecDType()``:

    with crtblas.Device() as gpu:
        c = gpu.matmul(a, b)
        w, v = gpu.eigh(a)

``crtblas.matmul`` and ``crtblas.eigh`` do the same on a shared default device.

Convert decimal constants from strings: ``np.array(["0.1"], dtype=crtblas.quad)``. The Python
literal ``0.1`` has already been rounded to FP64.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from collections.abc import Iterator
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from numpy_quaddtype import QuadPrecDType

__all__ = ["CrtblasError", "Device", "DeviceInfo", "EighResult", "eigh", "list_devices", "matmul", "quad"]
__version__ = "0.1.0"

#: NumPy dtype of FP128 arrays (IEEE binary128).
quad = QuadPrecDType()


class CrtblasError(RuntimeError):
    """The GPU could not do the computation. The message says why."""


class DeviceInfo(NamedTuple):
    index: int
    name: str
    usable: bool  #: supports everything crtblas needs
    tensor_cores: bool  #: uses the fast cooperative-matrix path


class EighResult(NamedTuple):
    eigenvalues: NDArray[Any]
    eigenvectors: NDArray[Any]


# --- C interface (include/crtblas.h and src/eigh_capi.cpp) ---

_ROW_MAJOR = 101
_NO_TRANS, _TRANS = 111, 112
_ERR_FALLBACK = 1
_ACCURACY = {"fast": 0, "accurate": 1, "strict": 2}
_FLAG_NONFINITE, _FLAG_SPREAD, _FLAG_TRUNCATED = 1, 2, 4


class _F128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


class _Info(ctypes.Structure):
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


class _Timing(ctypes.Structure):
    _fields_ = [
        ("split_ms", ctypes.c_double),
        ("gemm_ms", ctypes.c_double),
        ("reconstruct_ms", ctypes.c_double),
        ("total_gpu_ms", ctypes.c_double),
        ("total_wall_ms", ctypes.c_double),
        ("flags", ctypes.c_uint32),
        ("max_spread", ctypes.c_uint32),
    ]


_FP64_EIGH = ctypes.CFUNCTYPE(
    None, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
)


def _load_library() -> ctypes.CDLL:
    path = os.environ.get("CRTBLAS_LIBRARY") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "crtblas_eigh.dll" if sys.platform == "win32" else "libcrtblas_eigh.so",
    )
    try:
        lib = ctypes.CDLL(path)
    except OSError as error:
        raise ImportError(
            f"could not load {path}: {error}. crtblas needs the Vulkan loader, which comes with the GPU "
            "driver on Windows and with a package such as libvulkan1 on Linux"
        ) from error
    ptr, i64, integer = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.crtblas_list_devices.argtypes = [ctypes.POINTER(_Info), integer]
    lib.crtblas_create.argtypes = [ctypes.c_char_p]
    lib.crtblas_create.restype = ptr
    lib.crtblas_destroy.argtypes = [ptr]
    lib.crtblas_destroy.restype = None
    lib.crtblas_device_info.argtypes = [ptr]
    lib.crtblas_device_info.restype = ctypes.POINTER(_Info)
    lib.crtblas_set_accuracy.argtypes = [ptr, integer]
    lib.crtblas_set_accuracy.restype = None
    for function, scalar in ((lib.crtblas_dgemm, ctypes.c_double), (lib.crtblas_qgemm, _F128)):
        function.argtypes = [
            ptr, integer, integer, integer, i64, i64, i64, scalar, ptr, i64, ptr, i64, scalar, ptr, i64,
            ctypes.POINTER(_Timing),
        ]  # fmt: skip
    lib.crtblas_eigh_f128.argtypes = [ptr, integer, ptr, ptr, ptr, _FP64_EIGH]
    return lib


_lib = _load_library()
_eigh_pid: int | None = None
_AFTER_FORK = (
    "crtblas was already used before this process was forked, and cannot be used again in the child; "
    'use multiprocessing.get_context("spawn")'
)


def list_devices() -> list[DeviceInfo]:
    """Return a :class:`DeviceInfo` for every Vulkan device."""
    count = _lib.crtblas_list_devices(None, 0)
    if count <= 0:
        return []
    infos = (_Info * count)()
    count = _lib.crtblas_list_devices(infos, count)
    return [_device_info(infos[i]) for i in range(count)]


def _device_info(info: _Info) -> DeviceInfo:
    usable = all((info.has_dp4a_signed, info.has_dp4a_unsigned, info.has_fp64, info.has_int64))
    return DeviceInfo(info.index, info.name.decode(errors="replace"), usable, bool(info.has_coop_matrix))


def _as_matrix(value: ArrayLike, name: str) -> NDArray[Any]:
    x = np.asarray(value)
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {x.shape}")
    if isinstance(x.dtype, QuadPrecDType):
        return x if x.dtype == quad else x.astype(quad)
    if np.can_cast(x.dtype, np.float64, "safe"):
        return x
    raise TypeError(f"{name} has unsupported dtype {x.dtype}; convert it to float64 or crtblas.quad")


def _blas_layout(x: NDArray[Any]) -> tuple[NDArray[Any], int, int]:
    """Return (array, transpose flag, leading dimension) for a row-major BLAS call, copying if needed."""
    if x.flags.aligned:
        if x.flags.c_contiguous:
            return x, _NO_TRANS, x.shape[1]
        if x.flags.f_contiguous:
            return x, _TRANS, x.shape[0]
    x = np.array(x, order="C")
    return x, _NO_TRANS, x.shape[1]


class Device:
    """One GPU.

    spec: device index or part of its name, e.g. ``Device("4070")``. By default the
    ``CRTBLAS_DEVICE`` environment variable or the best available GPU is used.

    accuracy: ``"fast"`` (default) is accurate relative to the largest entries of each row of ``a``
    and column of ``b``. ``"accurate"`` raises :class:`CrtblasError` if those entries differ so much
    in size that small ones would lose many digits. ``"strict"`` raises it if any input digit would
    be lost. ``eigh`` always uses ``"fast"``.

    Use it in a ``with`` block, or call :meth:`close`, to free the GPU memory at a known point.
    Calls from several threads are safe and run one after another. Do not use crtblas in a process
    forked from one that already used it: choose the "spawn" start method of multiprocessing.
    """

    def __init__(self, spec: str | int | None = None, accuracy: str = "fast") -> None:
        self._ctx = None
        if accuracy not in _ACCURACY:
            raise ValueError(f"accuracy must be one of {', '.join(_ACCURACY)}, got {accuracy!r}")
        self._accuracy = _ACCURACY[accuracy]
        self._lock = threading.Lock()
        self._pid = os.getpid()
        if isinstance(spec, int) and not 0 <= spec < len(list_devices()):
            raise CrtblasError(self._no_device(spec))
        self._ctx = _lib.crtblas_create(None if spec is None else str(spec).encode())
        if not self._ctx:
            raise CrtblasError(self._no_device(spec))
        self.info = _device_info(_lib.crtblas_device_info(self._ctx).contents)

    @staticmethod
    def _no_device(spec: object) -> str:
        names = ", ".join(f"{d.index}: {d.name}{'' if d.usable else ' (not usable)'}" for d in list_devices())
        return f"could not open device {spec!r}. Vulkan devices: {names or 'none'}"

    def close(self) -> None:
        """Free the GPU resources. Repeated calls are harmless."""
        if self._pid != os.getpid():  # the lock may have been held during the fork
            self._ctx = None
            return
        with self._lock:
            ctx, self._ctx = self._ctx, None
            if ctx:
                _lib.crtblas_destroy(ctx)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_ctx", None):
            self.close()

    def __repr__(self) -> str:
        return f"<crtblas.Device {self.info.index}: {self.info.name}>"

    @contextlib.contextmanager
    def _context(self) -> Iterator[int]:
        """Hold the lock and give the native context."""
        if self._pid != os.getpid():  # check first: the lock may have been held during the fork
            raise CrtblasError(_AFTER_FORK)
        with self._lock:
            if not self._ctx:
                raise CrtblasError("this Device is closed")
            yield self._ctx

    def matmul(self, a: ArrayLike, b: ArrayLike) -> NDArray[Any]:
        """Matrix product of two 2-D arrays.

        If either array is FP128, the result is FP128. Otherwise both are treated as float64.
        """
        x, y = _as_matrix(a, "a"), _as_matrix(b, "b")
        if x.shape[1] != y.shape[0]:
            raise ValueError(f"shapes {x.shape} and {y.shape} do not match")
        is_quad = quad in (x.dtype, y.dtype)
        dtype = quad if is_quad else np.dtype(np.float64)
        rows, cols, inner = x.shape[0], y.shape[1], x.shape[1]
        if 0 in (rows, cols, inner):
            return np.zeros((rows, cols), dtype=dtype)
        x, trans_x, ldx = _blas_layout(x.astype(dtype, copy=False))
        y, trans_y, ldy = _blas_layout(y.astype(dtype, copy=False))
        out = np.empty((rows, cols), dtype=dtype)
        one, zero = (_F128(0, 0x3FFF << 48), _F128(0, 0)) if is_quad else (1.0, 0.0)
        gemm = _lib.crtblas_qgemm if is_quad else _lib.crtblas_dgemm
        timing = _Timing()
        with self._context() as ctx:
            _lib.crtblas_set_accuracy(ctx, self._accuracy)
            status = gemm(
                ctx, _ROW_MAJOR, trans_x, trans_y, rows, cols, inner, one, x.ctypes.data, ldx,
                y.ctypes.data, ldy, zero, out.ctypes.data, cols, ctypes.byref(timing),
            )  # fmt: skip
        if status != 0:
            raise CrtblasError(self._gemm_error(status, timing.flags, (rows, inner, cols)))
        return out

    def _gemm_error(self, status: int, flags: int, shape: tuple[int, ...]) -> str:
        if status == _ERR_FALLBACK:
            if flags & _FLAG_NONFINITE:
                return "the input contains NaN or infinity"
            if flags & (_FLAG_SPREAD | _FLAG_TRUNCATED):
                return "entries within a row of a or a column of b differ too much in size for this accuracy mode"
            return f"a product of size {' x '.join(map(str, shape))} is too large for {self.info.name}"
        return f"Vulkan error in crtblas (status {status}), possibly out of GPU memory"

    def eigh(self, a: ArrayLike) -> EighResult:
        """All eigenvalues (ascending) and eigenvectors of a real symmetric matrix, in FP128.

        Like ``numpy.linalg.eigh``, uses only the lower triangle and returns the eigenvector of
        ``eigenvalues[i]`` in column ``eigenvectors[:, i]``. Errors are about 1e-34 times the
        largest eigenvalue. The extra digits are only meaningful if ``a`` itself is known to more
        than FP64 precision.
        """
        x = _as_matrix(a, "a")
        n = x.shape[0]
        if n != x.shape[1]:
            raise ValueError(f"a must be square, got shape {x.shape}")
        x = np.require(x.astype(quad, copy=False), requirements=["C", "A"])
        values, vectors = np.empty(n, dtype=quad), np.empty((n, n), dtype=quad)
        if n == 0:
            return EighResult(values, vectors)
        failure: list[BaseException] = []

        def fp64_eigh(m: int, matrix: Any, eigenvalues: Any, ok: Any) -> None:
            try:
                block = np.ctypeslib.as_array(matrix, (m, m))
                w, v = np.linalg.eigh(block)
                block[:] = v.T
                np.ctypeslib.as_array(eigenvalues, (m,))[:] = w
                ok[0] = 1
            except BaseException as error:  # must not propagate into C; raised again below
                failure.append(error)

        global _eigh_pid
        if _eigh_pid not in (None, os.getpid()):  # its OpenMP threads do not survive a fork
            raise CrtblasError(_AFTER_FORK)
        with self._context() as ctx:
            _eigh_pid = os.getpid()
            _lib.crtblas_set_accuracy(ctx, _ACCURACY["fast"])
            status = _lib.crtblas_eigh_f128(
                ctx, n, x.ctypes.data, values.ctypes.data, vectors.ctypes.data, _FP64_EIGH(fp64_eigh)
            )
        if failure:
            raise failure[0]
        if status == 2:  # Ctrl-C arrived just before the callback's try block, where ctypes drops it
            raise KeyboardInterrupt
        if status == -1:
            raise MemoryError(f"not enough memory for eigh with n = {n}")
        if status != 0:
            reasons = {
                1: "the input contains NaN or infinity, or is too large",
                3: f"a {n} x {n} matrix is too large for {self.info.name}",
                4: "eigh did not converge",
            }
            raise CrtblasError(reasons.get(status, f"eigh failed (status {status})"))
        return EighResult(values, vectors)


_default: Device | None = None
_default_lock = threading.Lock()


def _default_device() -> Device:
    global _default
    if _default is None:
        with _default_lock:
            if _default is None:
                _default = Device()
    return _default


def matmul(a: ArrayLike, b: ArrayLike) -> NDArray[Any]:
    """Matrix product on the default device. See :meth:`Device.matmul`."""
    return _default_device().matmul(a, b)


def eigh(a: ArrayLike) -> EighResult:
    """FP128 symmetric eigendecomposition on the default device. See :meth:`Device.eigh`."""
    return _default_device().eigh(a)
