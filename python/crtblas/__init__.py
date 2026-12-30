"""Fast FP128 (quad precision) and FP64 matrix products, linear systems and eigenvalues on consumer GPUs.

FP128 arrays use the dtype ``crtblas.quad``, which is ``numpy_quaddtype.QuadPrecDType()``:

    with crtblas.Device() as gpu:
        c = gpu.matmul(a, b)
        w, v = gpu.eigh(a)
        x = gpu.solve(a, b)
        x = gpu.solve_spd(a, b, bits=512)  # a positive definite, with mpmath numbers

``crtblas.matmul``, ``crtblas.eigh``, ``crtblas.solve`` and ``crtblas.solve_spd`` do the same on a shared
default device.

Convert decimal constants from strings: ``np.array(["0.1"], dtype=crtblas.quad)``. The Python
literal ``0.1`` has already been rounded to FP64.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple, Self, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from numpy_quaddtype import QuadPrecDType

__all__ = [
    "CrtblasError",
    "Device",
    "DeviceArray",
    "DeviceInfo",
    "EighResult",
    "eigh",
    "list_devices",
    "matmul",
    "quad",
    "solve",
    "solve_spd",
]
__version__ = "0.4.2"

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


# --- C interface (include/crtblas.h, src/eigh_capi.cpp, src/quad_ops.cpp and src/multiprecision.cpp) ---

_ROW_MAJOR = 101
_NO_TRANS, _TRANS, _CONJ_TRANS = 111, 112, 113
_ERR_FALLBACK, _ERR_CORRUPTED = 1, 2
_ACCURACY = {"fast": 0, "accurate": 1, "strict": 2}
_VERIFY = {"off": 0, "fast": 1, "full": 2}
_FLAG_NONFINITE, _FLAG_SPREAD, _FLAG_TRUNCATED = 1, 2, 4
_ADD, _SUBTRACT, _MULTIPLY, _TO_QUAD, _TO_FP64, _LARGEST = range(6)  # src/quad_ops.cpp
_SINGULAR = "the matrix is singular, or too close to it for FP128"


class _F128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


class _C128(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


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
    lib.crtblas_set_verify.argtypes = [ptr, integer]
    for function, scalar in (
        (lib.crtblas_dgemm, ctypes.c_double),
        (lib.crtblas_zgemm, _C128),
        (lib.crtblas_qgemm, _F128),
        (lib.crtblas_dgemm_dev, ctypes.c_double),
        (lib.crtblas_qgemm_dev, _F128),
    ):
        function.argtypes = [
            ptr, integer, integer, integer, i64, i64, i64, scalar, ptr, i64, ptr, i64, scalar, ptr, i64,
            ctypes.POINTER(_Timing),
        ]  # fmt: skip
    lib.crtblas_buf_alloc.argtypes = [ptr, ctypes.c_size_t]
    lib.crtblas_buf_alloc.restype = ptr
    lib.crtblas_buf_free.argtypes = [ptr, ptr]
    lib.crtblas_buf_free.restype = None
    lib.crtblas_buf_size.argtypes = [ptr]
    lib.crtblas_buf_size.restype = ctypes.c_size_t
    lib.crtblas_buf_upload.argtypes = [ptr, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t]
    lib.crtblas_buf_download.argtypes = [ptr, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t]
    lib.crtblas_eigh_f128.argtypes = [ptr, integer, ptr, ptr, ptr, _FP64_EIGH]
    lib.crtblas_quad_op.argtypes = [integer, i64, i64, ptr, ptr, ptr, ptr, ptr]
    lib.crtblas_quad_op.restype = None
    lib.crtblas_spd_limbs.argtypes = [integer]
    lib.crtblas_spd_solve.argtypes = [ptr, integer, i64, i64, i64, ptr, ptr, i64, ptr, ptr, ptr, ptr]
    return lib


_lib = _load_library()
_openmp_pid: int | None = None
_AFTER_FORK = (
    "crtblas was already used before this process was forked, and cannot be used again in the child; "
    'use multiprocessing.get_context("spawn")'
)


def _use_openmp() -> None:
    global _openmp_pid
    if _openmp_pid not in (None, os.getpid()):  # its threads do not survive a fork
        raise CrtblasError(_AFTER_FORK)
    _openmp_pid = os.getpid()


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
    if np.can_cast(x.dtype, np.float64, "safe") or np.can_cast(x.dtype, np.complex128, "safe"):
        return x
    raise TypeError(f"{name} has unsupported dtype {x.dtype}; convert it to float64, complex128, or crtblas.quad")


def _blas_layout(x: NDArray[Any]) -> tuple[NDArray[Any], int, int]:
    """Return (array, transpose flag, leading dimension) for a row-major BLAS call, copying if needed."""
    if x.flags.aligned:
        if x.flags.c_contiguous:
            return x, _NO_TRANS, x.shape[1]
        if x.flags.f_contiguous:
            return x, _TRANS, x.shape[0]
    x = np.array(x, order="C")
    return x, _NO_TRANS, x.shape[1]


def _quad_op(op: int, a: NDArray[Any], b: NDArray[Any] | None = None) -> NDArray[Any]:
    """One of the operations in src/quad_ops.cpp, in threads. b is broadcast to the shape of a."""
    b = a if b is None else np.broadcast_to(b, a.shape)
    rows, cols = a.shape
    result = np.empty((rows, 1 if op == _LARGEST else cols), dtype=np.float64 if op == _TO_FP64 else quad)
    size = max(rows // 64 + 1, 50_000 * rows // a.size)  # threads do not pay off for smaller blocks

    def work(start: int) -> None:
        x, y, z = (array[start : start + size] for array in (a, b, result))
        _lib.crtblas_quad_op(
            op, len(x), cols, x.ctypes.data, x.ctypes.strides, y.ctypes.data, y.ctypes.strides, z.ctypes.data
        )

    if size >= rows:
        work(0)
    else:
        with ThreadPoolExecutor() as pool:
            list(pool.map(work, range(0, rows, size)))  # list() raises the errors of the threads
    return result


def _to_quad(x: NDArray[Any]) -> NDArray[Any]:
    return _quad_op(_TO_QUAD, x) if x.dtype == np.float64 else x.astype(quad, copy=False)


def _row_scale(largest: NDArray[Any]) -> NDArray[Any]:
    """Powers of two that bring the largest entry of each row to between 0.5 and 1."""
    return np.ldexp(np.ones_like(largest), -np.frexp(largest)[1])


def _integer(value: Any) -> tuple[int, int]:
    """(m, e) with value = m * 2**e, for one element of an object array."""
    if isinstance(value, (int, np.integer)):
        return int(value), 0
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise CrtblasError("the input contains NaN or infinity")
        m, d = value.as_integer_ratio()
        return m, 1 - d.bit_length()
    if hasattr(value, "_mpf_"):  # mpmath
        sign, m, e, _ = value._mpf_
        if not m and e:
            raise CrtblasError("the input contains NaN or infinity")
        return int(-m if sign else m), int(e)
    raise TypeError(f"unsupported number of type {type(value).__name__}; use mpmath.mpf, int or float")


def _integers(x: NDArray[Any], lower: bool = False) -> tuple[NDArray[np.uint64], NDArray[np.int64]]:
    """Whole numbers m (little-endian limbs in two's complement, last axis) and e with x = m * 2**e, exactly.

    With ``lower``, everything above the diagonal is taken as zero."""
    if isinstance(x.dtype, QuadPrecDType):
        bits = np.ascontiguousarray(x).view(np.uint64).reshape(*x.shape, 2)
        low, high = bits[..., 0], bits[..., 1]
        exponent = (high >> np.uint64(48) & np.uint64(0x7FFF)).astype(np.int64)
        fraction = high & np.uint64(0xFFFFFFFFFFFF)
        if (exponent == 0x7FFF).any():
            raise CrtblasError("the input contains NaN or infinity")
        fraction |= (exponent != 0).astype(np.uint64) << np.uint64(48)
        minus = high >> np.uint64(63) != 0
        m = np.stack([np.where(minus, ~low + np.uint64(1), low),
                      np.where(minus, ~fraction + (low == 0), fraction)], axis=-1).astype(np.uint64)  # fmt: skip
        return m, np.maximum(exponent, 1) - 16494 - 1
    if x.dtype.kind == "f" and x.dtype.itemsize <= 8:
        if not np.isfinite(x).all():
            raise CrtblasError("the input contains NaN or infinity")
        m, e = np.frexp(x.astype(np.float64))
        return np.ldexp(m, 53).astype(np.int64).view(np.uint64)[..., None], e.astype(np.int64) - 53
    if x.dtype.kind in "bi" or (x.dtype.kind == "u" and x.dtype.itemsize < 8):
        return np.ascontiguousarray(x.astype(np.int64)).view(np.uint64)[..., None], np.zeros(x.shape, np.int64)
    if x.dtype.kind not in "uO":
        raise TypeError(f"unsupported dtype {x.dtype}; use real NumPy arrays or arrays of mpmath.mpf")
    zero, cols = (0, 0), x.shape[1]
    pairs = [
        pair
        for i, row in enumerate(x.tolist())
        for pair in ([*map(_integer, row[: i + 1]), *[zero] * (cols - i - 1)] if lower else map(_integer, row))
    ]
    exponents = [e if m else 0 for m, e in pairs]
    if max(map(abs, exponents), default=0) > 2**60:
        raise CrtblasError("the input contains numbers that are too large or too small")
    words = max((m.bit_length() for m, _ in pairs), default=0) // 64 + 1
    data = b"".join([m.to_bytes(8 * words, "little", signed=True) for m, _ in pairs])
    return np.frombuffer(data, np.uint64).reshape(*x.shape, words), np.array(exponents, np.int64).reshape(x.shape)


def _fp64_inverse(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return x with x @ a close to 1. For ill-conditioned matrices, np.linalg.inv(a) only makes a @ x close to 1."""
    try:
        x = np.linalg.inv(a.T).T
    except np.linalg.LinAlgError:  # often only because of the rounding to FP64, so change the last digits
        noise = np.random.default_rng(0).uniform(-1, 1, a.shape)
        x = np.linalg.inv((a * (1 + 2.0**-48 * noise)).T).T
    if not np.isfinite(x).all():
        raise np.linalg.LinAlgError(_SINGULAR)
    return x


class DeviceArray:
    """A 2-D float64 or FP128 matrix kept in GPU memory.

    Create one with :meth:`Device.upload` or :meth:`Device.empty`, pass it to :meth:`Device.matmul`
    to run matrix products without copying back and forth over PCIe, and call :meth:`to_numpy` when
    you need the data on the CPU. ``.T`` returns a zero-copy transposed view.
    """

    def __init__(
        self,
        device: Device,
        buf: int | None,
        shape: tuple[int, int],
        dtype: np.dtype[Any],
        *,
        transposed: bool = False,
        owner: DeviceArray | None = None,
    ) -> None:
        self._device = device
        self._buf = buf
        self._shape = shape
        self._dtype = dtype
        self._transposed = transposed
        self._owner = owner

    @property
    def device(self) -> Device:
        return self._device

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._dtype

    @property
    def ndim(self) -> int:
        return 2

    @property
    def T(self) -> DeviceArray:
        """Zero-copy transposed view sharing the same GPU buffer."""
        root = self._owner or self
        return DeviceArray(
            self._device,
            root._buf,
            (self._shape[1], self._shape[0]),
            self._dtype,
            transposed=not self._transposed,
            owner=root,
        )

    def _raw_buf(self) -> int | None:
        """The native handle. Only valid while the device lock is held: another thread may close the array."""
        root = self._owner or self
        if 0 in self._shape:
            return None
        if root._buf is None:
            raise CrtblasError("this DeviceArray is closed")
        return root._buf

    def _blas_args(self) -> tuple[int | None, int, int]:
        """Return (buf_handle, trans_flag, ld) for a row-major BLAS call. Needs the device lock."""
        buf = self._raw_buf()
        if self._transposed:
            return buf, _TRANS, self._shape[0]
        return buf, _NO_TRANS, self._shape[1]

    def upload(self, a: ArrayLike) -> None:
        """Overwrite this GPU matrix in-place from a host 2-D array of matching shape."""
        if self._owner is not None:
            raise CrtblasError("cannot upload into a transposed view; upload into the original DeviceArray")
        x = _as_matrix(a, "a")
        if np.issubdtype(x.dtype, np.complexfloating):
            raise TypeError("DeviceArray supports only float64 and crtblas.quad, not complex data")
        if isinstance(x.dtype, QuadPrecDType) and self._dtype != quad:
            raise TypeError("uploading crtblas.quad data to a float64 DeviceArray would round it; use a crtblas.quad "
                            "DeviceArray, or convert the data with .astype(np.float64)")
        if x.shape != self._shape:
            raise ValueError(f"expected shape {self._shape}, got {x.shape}")
        if 0 in self._shape:
            return
        x = np.require(x.astype(self._dtype, copy=False), requirements=["C", "A"])
        with self._device._context() as ctx:
            status = _lib.crtblas_buf_upload(ctx, self._raw_buf(), 0, x.ctypes.data, x.nbytes)
        if status != 0:
            raise CrtblasError(f"GPU upload failed (status {status})")

    def to_numpy(self) -> NDArray[Any]:
        """Download this matrix from the GPU into a NumPy array."""
        if 0 in self._shape:
            return np.empty(self._shape, dtype=self._dtype)
        phys_shape = (self._shape[1], self._shape[0]) if self._transposed else self._shape
        out = np.empty(phys_shape, dtype=self._dtype)
        with self._device._context() as ctx:
            status = _lib.crtblas_buf_download(ctx, self._raw_buf(), 0, out.ctypes.data, out.nbytes)
        if status != 0:
            raise CrtblasError(f"GPU download failed (status {status})")
        return np.ascontiguousarray(out.T) if self._transposed else out

    def close(self) -> None:
        """Free the GPU buffer. Views do not free their owner's buffer. Repeated calls are harmless."""
        if self._owner is not None or self._buf is None:
            return
        dev = self._device
        if dev._pid != os.getpid():
            self._buf = None
            return
        with dev._lock:
            buf, self._buf = self._buf, None
            dev._free(buf)
        dev._free_released()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        # The garbage collector may run this in the middle of a call that holds the lock: never wait for it.
        if getattr(self, "_owner", None) is None and getattr(self, "_buf", None):
            buf, self._buf = self._buf, None
            self._device._release(buf)

    def __repr__(self) -> str:
        closed = (self._owner or self)._buf is None or not self._device._ctx
        state = "closed" if closed and 0 not in self._shape else "open"
        return f"<crtblas.DeviceArray shape={self._shape} dtype={self._dtype} {state}>"


class Device:
    """One GPU.

    spec: device index or part of its name, e.g. ``Device("4070")``. By default the
    ``CRTBLAS_DEVICE`` environment variable or the best available GPU is used.

    accuracy: ``"fast"`` (default) is accurate relative to the largest entries of each row of ``a``
    and column of ``b``. ``"accurate"`` raises :class:`CrtblasError` if those entries differ so much
    in size that a result could lose many digits. ``"strict"`` raises it if any input digit would
    be lost. ``eigh`` and ``solve`` always use ``"fast"``.

    verify: lets the GPU check its products, except those of ``solve_spd``. ``"fast"`` takes almost no time
    and finds most errors. ``"full"`` takes longer and misses practically none. If a product is wrong, for
    example because the GPU is unstable, ``matmul`` and ``solve`` raise :class:`CrtblasError`, and ``eigh``
    first tries again. By default, the ``CRTBLAS_VERIFY`` environment variable decides, else ``"off"``.

    Use it in a ``with`` block, or call :meth:`close`, to free the GPU memory at a known point.
    Calls from several threads are safe and run one after another. Do not use crtblas in a process
    forked from one that already used it: choose the "spawn" start method of multiprocessing.
    """

    def __init__(self, spec: str | int | None = None, accuracy: str = "fast", *, verify: str | None = None) -> None:
        self._ctx = None
        if accuracy not in _ACCURACY:
            raise ValueError(f"accuracy must be one of {', '.join(_ACCURACY)}, got {accuracy!r}")
        if verify is not None and verify not in _VERIFY:
            raise ValueError(f"verify must be one of {', '.join(_VERIFY)}, got {verify!r}")
        self._accuracy = _ACCURACY[accuracy]
        self._lock = threading.Lock()
        self._pid = os.getpid()
        # Native handles, not DeviceArrays: weak references to those are already dead when the garbage
        # collector takes the Device and its arrays together.
        self._buffers: set[int] = set()  # allocated and not freed yet; guarded by the lock
        self._released: deque[int | None] = deque()  # left by __del__ to be freed; None is the Device itself
        if isinstance(spec, int) and not 0 <= spec < len(list_devices()):
            raise CrtblasError(self._no_device(spec))
        self._ctx = _lib.crtblas_create(None if spec is None else str(spec).encode())
        if not self._ctx:
            raise CrtblasError(self._no_device(spec))
        if verify is not None and _lib.crtblas_set_verify(self._ctx, _VERIFY[verify]) != 0:
            self.close()
            raise CrtblasError("could not set up the check of the products on the GPU")
        self.info = _device_info(_lib.crtblas_device_info(self._ctx).contents)

    @staticmethod
    def _no_device(spec: object) -> str:
        names = ", ".join(f"{d.index}: {d.name}{'' if d.usable else ' (not usable)'}" for d in list_devices())
        spec = os.environ.get("CRTBLAS_DEVICE", "") if spec is None else spec
        problem = "found no usable GPU" if spec == "" else f"could not open device {spec!r}"
        return f"{problem}. Vulkan devices: {names or 'none'}"

    def close(self) -> None:
        """Free the GPU resources. Repeated calls are harmless."""
        if self._pid != os.getpid():  # the lock may have been held during the fork
            self._ctx = None
            return
        with self._lock:
            self._destroy()

    def _destroy(self) -> None:
        """Free the buffers, then the context. Needs the lock."""
        ctx, self._ctx = self._ctx, None
        if ctx:
            while self._buffers:
                _lib.crtblas_buf_free(ctx, self._buffers.pop())
            _lib.crtblas_destroy(ctx)

    def _free(self, buf: int | None) -> None:
        """Free one buffer, unless that has already happened. Needs the lock."""
        if self._ctx and buf in self._buffers:
            self._buffers.remove(buf)
            _lib.crtblas_buf_free(self._ctx, buf)

    def _release(self, item: int | None) -> None:
        """Free a buffer, or the Device if None, now or when the running call ends. Never waits."""
        if self._pid == os.getpid():
            self._released.append(item)
            self._free_released()

    def _free_released(self) -> None:
        # Whoever holds the lock calls this again after releasing it, so nothing stays in the queue.
        while self._released and self._lock.acquire(blocking=False):
            try:
                self._drain()
            finally:
                self._lock.release()

    def _drain(self) -> None:
        """Free everything in the queue. Needs the lock."""
        while self._released:
            item = self._released.popleft()
            if item is None:
                self._destroy()
            else:
                self._free(item)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_ctx", None):
            self._release(None)

    def __repr__(self) -> str:
        return f"<crtblas.Device {self.info.index}: {self.info.name}>"

    @contextlib.contextmanager
    def _context(self) -> Iterator[int]:
        """Hold the lock and give the native context."""
        if self._pid != os.getpid():  # check first: the lock may have been held during the fork
            raise CrtblasError(_AFTER_FORK)
        try:
            with self._lock:
                self._drain()
                if not self._ctx:
                    raise CrtblasError("this Device is closed")
                yield self._ctx
        finally:
            self._free_released()

    def empty(self, shape: tuple[int, int], dtype: Any = np.float64) -> DeviceArray:
        """Allocate an uninitialized 2-D GPU matrix (float64 or crtblas.quad)."""
        if len(shape) != 2 or shape[0] < 0 or shape[1] < 0:
            raise ValueError(f"shape must be two non-negative integers, got {shape!r}")
        rows, cols = int(shape[0]), int(shape[1])
        dt = quad if (dtype is quad or isinstance(dtype, QuadPrecDType)) else np.dtype(dtype)
        if dt != quad and dt != np.dtype(np.float64):
            raise TypeError(f"unsupported dtype {dtype!r}; use float64 or crtblas.quad")
        if 0 in (rows, cols):
            return DeviceArray(self, None, (rows, cols), dt)
        nbytes = rows * cols * dt.itemsize
        with self._context() as ctx:
            buf = _lib.crtblas_buf_alloc(ctx, nbytes)
            if buf:
                self._buffers.add(buf)
        if not buf:
            raise CrtblasError(f"failed to allocate {nbytes} bytes on {self.info.name}")
        return DeviceArray(self, buf, (rows, cols), dt)

    def upload(self, a: ArrayLike) -> DeviceArray:
        """Copy a 2-D host matrix to GPU memory and return a :class:`DeviceArray`."""
        x = _as_matrix(a, "a")
        if np.issubdtype(x.dtype, np.complexfloating):
            raise TypeError("DeviceArray supports only float64 and crtblas.quad; use matmul() directly for complex128")
        dt = quad if isinstance(x.dtype, QuadPrecDType) else np.dtype(np.float64)
        da = self.empty(x.shape, dtype=dt)
        try:
            da.upload(x)
        except BaseException:
            da.close()
            raise
        return da

    @overload
    def matmul(self, a: DeviceArray, b: DeviceArray, *, out: DeviceArray | None = None) -> DeviceArray: ...

    @overload
    def matmul(self, a: ArrayLike, b: ArrayLike, *, out: None = None) -> NDArray[Any]: ...

    def matmul(
        self,
        a: ArrayLike | DeviceArray,
        b: ArrayLike | DeviceArray,
        *,
        out: DeviceArray | None = None,
    ) -> NDArray[Any] | DeviceArray:
        """Matrix product of two 2-D arrays (either both on CPU or both :class:`DeviceArray` on this GPU).

        When ``a`` and ``b`` are :class:`DeviceArray` instances on this device, the product runs
        entirely on the GPU and returns a :class:`DeviceArray` (writing into ``out`` if provided).
        If that raises :class:`CrtblasError`, the contents of ``out`` are undefined.
        Otherwise both are treated as host arrays and a NumPy array is returned.
        """
        a_dev, b_dev = isinstance(a, DeviceArray), isinstance(b, DeviceArray)
        if a_dev or b_dev or out is not None:
            if not (a_dev and b_dev):
                raise TypeError("for GPU-resident matmul, both a and b must be DeviceArray instances")
            assert isinstance(a, DeviceArray) and isinstance(b, DeviceArray)
            return self._matmul_dev(a, b, out=out)

        x, y = _as_matrix(a, "a"), _as_matrix(b, "b")
        if x.shape[1] != y.shape[0]:
            raise ValueError(f"shapes {x.shape} and {y.shape} do not match")
        is_quad = quad in (x.dtype, y.dtype)
        is_complex = np.issubdtype(x.dtype, np.complexfloating) or np.issubdtype(y.dtype, np.complexfloating)
        if is_quad and is_complex:
            raise TypeError("complex FP128 is not supported; use complex128 or real crtblas.quad")
        dtype = quad if is_quad else (np.dtype(np.complex128) if is_complex else np.dtype(np.float64))
        rows, cols, inner = x.shape[0], y.shape[1], x.shape[1]
        if 0 in (rows, cols, inner):
            return np.zeros((rows, cols), dtype=dtype)
        x, trans_x, ldx = _blas_layout(x.astype(dtype, copy=False))
        y, trans_y, ldy = _blas_layout(y.astype(dtype, copy=False))
        res = np.empty((rows, cols), dtype=dtype)
        if is_quad:
            one, zero, gemm = _F128(0, 0x3FFF << 48), _F128(0, 0), _lib.crtblas_qgemm
        elif is_complex:
            one, zero, gemm = _C128(1.0, 0.0), _C128(0.0, 0.0), _lib.crtblas_zgemm
        else:
            one, zero, gemm = 1.0, 0.0, _lib.crtblas_dgemm
        timing = _Timing()
        with self._context() as ctx:
            _lib.crtblas_set_accuracy(ctx, self._accuracy)
            status = gemm(
                ctx, _ROW_MAJOR, trans_x, trans_y, rows, cols, inner, one, x.ctypes.data, ldx,
                y.ctypes.data, ldy, zero, res.ctypes.data, cols, ctypes.byref(timing),
            )  # fmt: skip
        if status != 0:
            raise CrtblasError(self._gemm_error(status, timing.flags, (rows, inner, cols)))
        return res

    def _matmul_dev(
        self, a: DeviceArray, b: DeviceArray, *, out: DeviceArray | None = None, accuracy: int | None = None
    ) -> DeviceArray:
        if a.device is not self or b.device is not self:
            raise ValueError("DeviceArray operands must belong to this Device")
        if a.dtype != b.dtype:
            raise TypeError(f"DeviceArray dtypes must match, got {a.dtype} and {b.dtype}")
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"shapes {a.shape} and {b.shape} do not match")
        rows, cols, inner = a.shape[0], b.shape[1], a.shape[1]
        is_quad = a.dtype == quad
        if out is not None:
            if not isinstance(out, DeviceArray) or out.device is not self:
                raise ValueError("out must be a DeviceArray on this Device")
            if out._owner is not None:
                raise ValueError("out cannot be a transposed view")
            if out.shape != (rows, cols) or out.dtype != a.dtype:
                raise ValueError(f"out must have shape {(rows, cols)} and dtype {a.dtype}")
            if 0 not in out.shape and (out is (a._owner or a) or out is (b._owner or b)):
                raise ValueError("out must not alias a or b")
            dst = out
        else:
            dst = self.empty((rows, cols), dtype=a.dtype)
        if 0 in (rows, cols):
            return dst
        if inner == 0:
            dst.upload(np.zeros((rows, cols), dtype=a.dtype))
            return dst
        one, zero = (_F128(0, 0x3FFF << 48), _F128(0, 0)) if is_quad else (1.0, 0.0)
        gemm = _lib.crtblas_qgemm_dev if is_quad else _lib.crtblas_dgemm_dev
        timing = _Timing()
        with self._context() as ctx:
            buf_a, trans_a, lda = a._blas_args()
            buf_b, trans_b, ldb = b._blas_args()
            buf_c = dst._raw_buf()
            _lib.crtblas_set_accuracy(ctx, self._accuracy if accuracy is None else accuracy)
            status = gemm(
                ctx, _ROW_MAJOR, trans_a, trans_b, rows, cols, inner, one, buf_a, lda,
                buf_b, ldb, zero, buf_c, cols, ctypes.byref(timing),
            )  # fmt: skip
        if status != 0:
            if out is None:
                dst.close()
            raise CrtblasError(self._gemm_error(status, timing.flags, (rows, inner, cols)))
        return dst

    def _gemm_error(self, status: int, flags: int, shape: tuple[int, ...]) -> str:
        if status == _ERR_CORRUPTED:
            return f"{self.info.name} computed a wrong product, which may mean that it is unstable or its memory is faulty"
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
        if np.issubdtype(x.dtype, np.complexfloating):
            raise TypeError(f"eigh supports only real symmetric matrices, got dtype {x.dtype}")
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

        with self._context() as ctx:
            _use_openmp()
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

    def solve(self, a: ArrayLike, b: ArrayLike) -> NDArray[Any]:
        """Solve ``a @ x = b`` for a square real matrix ``a``, in FP128.

        Like ``numpy.linalg.solve``, takes a vector ``b`` or a matrix with one right-hand side in each
        column. Errors are about 1e-34 times the largest entry in the same column of ``x``, even if ``a``
        is so ill-conditioned that FP64 gets no digit right. From a condition number of about 1e30 on, it
        raises ``numpy.linalg.LinAlgError`` instead. The extra digits are only meaningful if ``a`` and
        ``b`` themselves are known to more than FP64 precision.
        """
        vector = np.ndim(b) == 1
        matrix, right = _as_matrix(a, "a"), _as_matrix(np.asarray(b)[:, None] if vector else b, "b")
        for value in matrix, right:
            if np.issubdtype(value.dtype, np.complexfloating):
                raise TypeError(f"solve supports only real matrices, got dtype {value.dtype}")
        n, count = right.shape
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"a must be square, got shape {matrix.shape}")
        if n != matrix.shape[0]:
            raise ValueError(f"shapes {matrix.shape} and {np.shape(b)} do not match")
        if 0 in right.shape:
            return np.empty(np.shape(b), dtype=quad)
        block = max(n, 1000)
        if count > block:  # because the refinement needs a count x count matrix
            return np.hstack([self.solve(matrix, right[:, i : i + block]) for i in range(0, count, block)])
        matrix, right = _to_quad(matrix), _to_quad(right)
        largest = _quad_op(_LARGEST, matrix)
        if not (np.isfinite(largest).all() and np.isfinite(_quad_op(_LARGEST, right)).all()):
            raise CrtblasError("the input contains NaN or infinity")

        buffers: dict[tuple[int, ...], tuple[DeviceArray, DeviceArray]] = {}

        def times(left: DeviceArray, x: NDArray[Any]) -> NDArray[Any]:
            if x.shape not in buffers:
                buffers[x.shape] = self.empty(x.shape, quad), self.empty((n, x.shape[1]), quad)
            on_gpu, result = buffers[x.shape]
            on_gpu.upload(x)
            return self._matmul_dev(left, on_gpu, out=result, accuracy=_ACCURACY["fast"]).to_numpy()

        def approximate(rest: NDArray[Any]) -> NDArray[np.float64]:
            """Solve matrix @ x = rest to a few digits."""
            for left in inverses:
                rest = times(left, rest)
            return inverse @ _quad_op(_TO_FP64, rest)

        # Scaling by powers of two is exact, and brings all numbers into the range of FP64. The largest entries of the
        # matrix become about 1, and those of right at least n, so that the largest entries of x are at least 1.
        rows = _row_scale(largest)
        matrix, right = _quad_op(_MULTIPLY, matrix, rows), _quad_op(_MULTIPLY, right, rows)
        columns, units = (_row_scale(_quad_op(_LARGEST, x.T)).T for x in (matrix, right))
        units = units * 2 ** (2 * n - 1).bit_length()
        matrix, right = _quad_op(_MULTIPLY, matrix, columns), _quad_op(_MULTIPLY, right, units)

        # What is left of a solution, right - matrix @ x, needs more digits than FP128 has, because most of them cancel.
        # But crtblas adds up exactly and rounds only once, so [matrix, right] @ [-x, 1] is accurate. Two parts keep all
        # digits of small entries: crtblas keeps at least 117 bits of a row, and next to 6144, FP128 rounds to
        # multiples of 2^-100. Do this before the inverses: NumPy's BLAS threads keep the cores busy for a while.
        system, shift = np.hstack([matrix, right]), np.array(6144).astype(quad)
        high = _quad_op(_SUBTRACT, _quad_op(_ADD, system, shift), shift)
        low = _quad_op(_SUBTRACT, system, high)

        # With a condition number above 1e16, no digit of the FP64 inverse is right. But multiplying the matrix by it
        # makes the condition number up to 1e16 times smaller. Repeat that until the inverses together solve systems
        # with known solutions to three digits. See docs/algorithm.md for the reference.
        inverses: list[DeviceArray] = []
        product, gpu_product = matrix, self.upload(matrix)
        vectors = np.random.default_rng(0).uniform(-1, 1, (n, 8))
        images = times(gpu_product, vectors.astype(quad))
        for _ in range(4):
            inverse = _fp64_inverse(_quad_op(_TO_FP64, product))
            if np.abs(approximate(images) - vectors).max() < 1e-3:
                break
            inverses.append(self.upload(_to_quad(inverse)))
            gpu_product = self._matmul_dev(inverses[-1], gpu_product, accuracy=_ACCURACY["fast"])
            product = gpu_product.to_numpy()
        else:
            raise np.linalg.LinAlgError(_SINGULAR)
        gpu_product.close()

        # Iterative refinement: every step solves for what is left, which adds at least three digits.
        gpu_high, gpu_low = self.upload(high), self.upload(low)
        stacked = np.vstack([np.zeros_like(right), np.eye(count)])  # [-x, 1]
        size = None
        for _ in range(40):
            step = approximate(_quad_op(_ADD, times(gpu_high, stacked), times(gpu_low, stacked)))
            stacked[:n] = _quad_op(_SUBTRACT, stacked[:n], _to_quad(step))
            change = np.abs(step).max(axis=0)
            size = change if size is None else size  # the first step finds x itself
            if (change <= 2.0**-111 * size).all():
                x = _quad_op(_MULTIPLY, _quad_op(_MULTIPLY, stacked[:n], -columns.T), 1 / units)
                return x[:, 0] if vector else x
        raise np.linalg.LinAlgError(_SINGULAR)

    def solve_spd(self, a: ArrayLike, b: ArrayLike, bits: int = 256) -> NDArray[Any]:
        """Solve ``a @ x = b`` for a symmetric positive definite matrix ``a``, with 64 to 1024 bits.

        ``a`` and ``b`` can be real NumPy arrays or ``crtblas.quad`` arrays, which are taken as exact, or arrays
        of ``mpmath.mpf``. Uses only the lower triangle of ``a``. ``b`` is a vector, or a matrix with one
        right-hand side in each column. Returns an array of ``mpmath.mpf``; needs the mpmath package.

        Like every solver, this loses about as many digits as the condition number of ``a`` has. So a matrix with
        a condition number of 1e50 (166 bits) leaves about 90 of 256 bits, relative to the largest entry in the
        same column of ``x``. If no digit would be left, or if ``a`` is not positive definite, it raises
        ``numpy.linalg.LinAlgError``.

        mpmath rounds its own results to 53 bits by default. Set ``mpmath.mp.prec`` before computing the entries
        of ``a`` and ``b`` or using ``x``.
        """
        try:
            import mpmath
        except ImportError as error:
            raise ImportError("solve_spd needs the mpmath package: pip install mpmath") from error
        if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or not 64 <= bits <= 1024:
            raise ValueError(f"bits must be a whole number from 64 to 1024, got {bits!r}")
        bits = int(bits)
        matrix, right = (np.asarray(x.tolist() if isinstance(x, mpmath.matrix) else x) for x in (a, b))
        shape = right.shape
        if right.ndim == 1:
            right = right[:, None]
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"a must be a square matrix, got shape {matrix.shape}")
        if right.ndim != 2 or len(right) != len(matrix):
            raise ValueError(f"shapes {matrix.shape} and {shape} do not match")
        n, count = right.shape
        if 0 in right.shape:
            return np.empty(shape, dtype=object)
        (a_man, a_exp), (b_man, b_exp) = _integers(matrix, lower=True), _integers(right)
        words = 2 * _lib.crtblas_spd_limbs(bits) + 1
        x_man, x_exp = np.empty((n, count, words), np.uint64), np.empty((n, count), np.int64)
        a_man, a_exp, b_man, b_exp = map(np.ascontiguousarray, (a_man, a_exp, b_man, b_exp))
        with self._context() as ctx:
            _use_openmp()
            status = _lib.crtblas_spd_solve(
                ctx, bits, n, count, a_man.shape[2], a_man.ctypes.data, a_exp.ctypes.data, b_man.shape[2],
                b_man.ctypes.data, b_exp.ctypes.data, x_man.ctypes.data, x_exp.ctypes.data,
            )  # fmt: skip
        if status == 1:
            raise np.linalg.LinAlgError("the matrix is not positive definite")
        if status == 2:
            raise np.linalg.LinAlgError(f"the matrix is singular, or too close to it for {bits} bits")
        if status == 5:
            raise MemoryError(f"not enough memory for solve_spd with n = {n}")
        if status != 0:
            raise CrtblasError(
                f"a {n} x {n} matrix with {bits} bits is too large for {self.info.name}"
                if status == 3
                else "Vulkan error in crtblas, possibly out of GPU memory"
            )
        data, size = x_man.tobytes(), 8 * words
        x = np.empty(n * count, dtype=object)
        for i, e in enumerate(x_exp.ravel().tolist()):
            m = int.from_bytes(data[i * size : (i + 1) * size], "little", signed=True)
            x[i] = mpmath.mp.make_mpf(mpmath.libmp.from_man_exp(m, e, bits, "n"))
        return x.reshape(shape)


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


def solve(a: ArrayLike, b: ArrayLike) -> NDArray[Any]:
    """FP128 solution of a linear system on the default device. See :meth:`Device.solve`."""
    return _default_device().solve(a, b)


def solve_spd(a: ArrayLike, b: ArrayLike, bits: int = 256) -> NDArray[Any]:
    """Solution of a positive definite system with up to 1024 bits. See :meth:`Device.solve_spd`."""
    return _default_device().solve_spd(a, b, bits)
