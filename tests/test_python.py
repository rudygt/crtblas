#!/usr/bin/env python3
"""Tests for the crtblas Python package.

Results are compared with numpy_quaddtype's own CPU arithmetic, which does not use crtblas.
Run through `make check-python`, or with pytest once the package is installed.
"""

import concurrent.futures
import contextlib
import ctypes
import faulthandler
import gc
import math
import multiprocessing
import os
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

import crtblas
from crtblas import CrtblasError, Device, quad

REPO = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(1)


def random_quad(rows, cols):
    """Random entries that need all 113 bits."""
    return (RNG.uniform(-1, 1, (rows, cols)).astype(quad) + RNG.uniform(-1, 1, (rows, cols)).astype(quad) * 2.0**-55) / 3


def error(a, b):
    return float(np.abs(a - b).max())


def raises(kind, text, function, *args):
    try:
        function(*args)
    except kind as e:
        assert text in str(e), f"expected {text!r} in error message {str(e)!r}"
    else:
        raise AssertionError(f"expected {kind.__name__}")


def test_matmul_fp128():
    a, b = random_quad(67, 90), random_quad(90, 53)
    want = a @ b
    got = crtblas.matmul(a, b)
    assert got.dtype == quad and got.shape == (67, 53)
    assert error(got, want) < 1e-32
    assert error((a.astype(np.float64) @ b.astype(np.float64)).astype(quad), want) > 1e-17  # FP64 is not enough


def test_matmul_layouts():
    a, b = random_quad(40, 60), random_quad(60, 50)
    want = a @ b
    assert error(crtblas.matmul(b.T, a.T), want.T) < 1e-32
    assert error(crtblas.matmul(np.asfortranarray(a), b), want) < 1e-32
    assert error(crtblas.matmul(a, np.asfortranarray(b)), want) < 1e-32
    assert error(crtblas.matmul(a[::3, ::-1], b[::-1, 1::2]), want[::3, 1::2]) < 1e-32
    assert error(crtblas.matmul(a[5:20], b[:, 7:9]), want[5:20, 7:9]) < 1e-32
    assert error(crtblas.matmul(a[:1], b[:, :1]), want[:1, :1]) < 1e-32
    assert error(crtblas.matmul(a[:, :1], b[:1]), a[:, :1] * b[:1]) < 1e-32


def test_matmul_dtypes():
    a, b = RNG.uniform(1, 2, (30, 40)), RNG.uniform(1, 2, (40, 20))
    got = crtblas.matmul(a, b)
    assert got.dtype == np.float64 and np.abs(got - a @ b).max() < 1e-12
    mixed = crtblas.matmul(a, b.astype(quad))
    assert mixed.dtype == quad and error(mixed, a.astype(quad) @ b.astype(quad)) < 1e-31
    assert crtblas.matmul(a.astype(np.float32), b).dtype == np.float64
    az = RNG.uniform(-1, 1, (30, 40)) + 1j * RNG.uniform(-1, 1, (30, 40))
    bz = RNG.uniform(-1, 1, (40, 20)) + 1j * RNG.uniform(-1, 1, (40, 20))
    gz = crtblas.matmul(az, bz)
    assert gz.dtype == np.complex128 and np.abs(gz - az @ bz).max() < 1e-12
    assert np.abs(crtblas.matmul(az.conj().T, az) - az.conj().T @ az).max() < 1e-12
    assert crtblas.matmul(az.astype(np.complex64), b).dtype == np.complex128
    big = np.array([[2**62 + 1]])
    assert int(crtblas.matmul(big, np.ones((1, 1), dtype=quad))[0, 0]) == 2**62 + 1  # no detour through FP64
    assert crtblas.matmul([[1, 2]], [[3], [4]])[0, 0] == 11


def test_matmul_empty():
    assert crtblas.matmul(np.zeros((0, 3)), np.zeros((3, 2))).shape == (0, 2)
    c = crtblas.matmul(np.zeros((2, 0), dtype=quad), np.zeros((0, 3)))
    assert c.shape == (2, 3) and c.dtype == quad and (c == 0).all()


def test_matmul_errors():
    a = np.ones((3, 3))
    raises(ValueError, "do not match", crtblas.matmul, a, np.ones((2, 3)))
    raises(ValueError, "2-dimensional", crtblas.matmul, a, np.ones(3))
    raises(TypeError, "complex FP128", crtblas.matmul, a.astype(quad), a.astype(complex))
    raises(TypeError, "real symmetric", crtblas.eigh, a.astype(complex))
    with Device() as gpu:
        for dtype in (np.float64, quad):
            raises(TypeError, "not complex", gpu.empty((3, 3), dtype).upload, a * 1j)
        raises(TypeError, "would round it", gpu.empty((3, 3)).upload, a.astype(quad))
    if np.finfo(np.longdouble).nmant > 52:  # on some platforms it is the same as float64
        raises(TypeError, "unsupported dtype", crtblas.matmul, a, a.astype(np.longdouble))
    for dtype in (np.float64, quad):
        bad = a.astype(dtype)
        bad[1, 1] = np.nan
        raises(CrtblasError, "NaN", crtblas.matmul, bad, a)
    raises(ValueError, "accuracy", Device, None, "exact")
    raises(CrtblasError, "no-such-gpu", Device, "no-such-gpu")
    raises(CrtblasError, "could not open device 256", Device, 256)  # not a part of the name


def test_devices():
    device = Device()
    assert device.info == crtblas.list_devices()[device.info.index] == Device(device.info.index).info
    assert device.info.usable and str(device.info.name) in repr(device)


def test_accuracy_modes():
    a = np.eye(40).astype(quad)
    a[0, 0] = np.array(["1.1"], dtype=quad)[0]
    a[0, 1] = np.array(["1.1e-40"], dtype=quad)[0]
    crtblas.matmul(a, a)
    raises(CrtblasError, "differ too much", Device(accuracy="accurate").matmul, a, a)
    a[0, 1] = np.array(["1.1e-3"], dtype=quad)[0]
    Device(accuracy="accurate").matmul(a, a)
    strict = Device(accuracy="strict")
    raises(CrtblasError, "differ too much", strict.matmul, a, a)
    assert float(strict.eigh(a).eigenvalues[-1]) == 1.1  # eigh always uses "fast"


def test_verify():
    """The checks accept correct results and find wrong numbers written into GPU memory."""
    a = RNG.uniform(-1, 1, (90, 90))
    a = a + a.T

    def corrupt(device, first):
        function = crtblas._lib.crtblas_debug_corrupt_sum
        function.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32]
        for i in range(8):  # enough for the fast check
            function(device._ctx, first + i, 123456789 + 977 * i)

    with Device() as plain:
        for mode in "fast", "full":
            with Device(verify=mode) as checked:
                for x in a, a.astype(quad) / 3, a + 1j:
                    want = plain.matmul(x, x)
                    assert (checked.matmul(x, x) == want).all()
                    corrupt(checked, 5 * 90 * 92 + 7)
                    raises(CrtblasError, "wrong product", checked.matmul, x, x)
                    assert (checked.matmul(x, x) == want).all()
                with checked.upload(a) as left:
                    corrupt(checked, 7)
                    raises(CrtblasError, "wrong product", checked.matmul, left, left)
                want = plain.solve(a, a[0])
                assert np.abs(checked.solve(a, a[0]) - want).max() < 1e-30
                corrupt(checked, 7)
                raises(CrtblasError, "wrong product", checked.solve, a, a[0])
                want = plain.eigh(a).eigenvalues
                corrupt(checked, 7)
                assert np.abs(checked.eigh(a).eigenvalues - want).max() < 1e-30
    raises(ValueError, "verify must be one of", lambda: Device(verify="yes"))
    with mock.patch.dict(os.environ, CRTBLAS_VERIFY="1"):
        raises(CrtblasError, "", Device)


def test_eigh():
    n = 90
    a = random_quad(n, n)
    a = a + a.T
    w, v = crtblas.eigh(a)
    assert w.dtype == v.dtype == quad and (np.diff(w) >= 0).all()
    top = float(np.abs(w).max())
    assert error(a @ v, v * w) < 1e-32 * top
    assert error(v.T @ v, np.eye(n)) < 1e-32
    assert np.abs(w.astype(np.float64) - np.linalg.eigvalsh(a.astype(np.float64))).max() < 1e-13 * top

    lower = a.copy()
    lower[np.triu_indices(n, 1)] = 99  # only the lower triangle may be used
    assert (crtblas.eigh(lower).eigenvalues == w).all()
    assert (crtblas.eigh(np.asfortranarray(lower)).eigenvalues == w).all()
    padded = np.full((2 * n, 3 * n), 99, dtype=quad)
    padded[::2, ::3] = lower
    assert (crtblas.eigh(padded[::2, ::3]).eigenvalues == w).all()


def test_eigh_close_eigenvalues():
    n = 60
    gap = np.array(["1e-25"], dtype=quad)[0]
    q, _ = np.linalg.qr(RNG.normal(size=(n, n)))
    q = q.astype(quad)
    for _ in range(3):
        q = q @ (3 * np.eye(n).astype(quad) - q.T @ q) / 2  # orthogonal to FP128 accuracy
    want = np.repeat(np.arange(1, n // 2 + 1), 2).astype(quad)
    want[1::2] += gap
    a = (q * want) @ q.T
    w, _ = crtblas.eigh((a + a.T) / 2)
    assert error(w, want) < 1e-31
    assert abs(float((w[1] - w[0]) / gap) - 1) < 1e-5


def test_eigh_special():
    w, v = crtblas.eigh(np.array([[2.0]]))
    assert w[0] == 2 and abs(v[0, 0]) == 1
    assert crtblas.eigh(np.zeros((0, 0))).eigenvectors.shape == (0, 0)
    assert (crtblas.eigh(np.zeros((4, 4))).eigenvalues == 0).all()
    raises(ValueError, "square", crtblas.eigh, np.ones((2, 3)))
    raises(CrtblasError, "NaN", crtblas.eigh, np.full((3, 3), np.nan))


def test_eigh_error_in_callback():
    original = np.linalg.eigh

    def failing(_):
        raise np.linalg.LinAlgError("injected")

    np.linalg.eigh = failing
    try:
        raises(np.linalg.LinAlgError, "injected", crtblas.eigh, np.eye(5))
    finally:
        np.linalg.eigh = original
    assert (crtblas.eigh(np.eye(5)).eigenvalues == 1).all()  # the device still works


def integer_hilbert(n):
    """A multiple of the Hilbert matrix with integer entries, which FP64 stores exactly up to n = 20."""
    i = np.arange(n)
    return math.lcm(*range(1, 2 * n)) // (i[:, None] + i + 1)


def test_quad_op():
    # The steps of solve in C++ must give the same bits as NumPy, also for special values and views of arrays.
    special = [0.0, -0.0, 1.0, -3.0, math.inf, -math.inf, 5e-324, 1.7e308]
    others = np.ldexp(random_quad(1, 592)[0], RNG.integers(-16490, 16380, 592))  # some are below the normal range
    values = np.concatenate([np.array(special).astype(quad), others])
    a, b = values.reshape(30, 20), RNG.permutation(values).reshape(30, 20)
    big = np.tile(a, (40, 20))  # large enough for threads
    with np.errstate(all="ignore"):
        for x, y in (a, b), (a[::-2, ::3], b[::-2, ::3]), (a.T, b.T), (a, b[:, :1]), (a, b[:1]), (big, big[::-1]):
            for op, function in (0, np.add), (1, np.subtract), (2, np.multiply):
                got, want = crtblas._quad_op(op, x, y), function(x, y)
                assert (np.isnan(got) == np.isnan(want)).all()
                assert np.where(np.isnan(got), 0, got).tobytes() == np.where(np.isnan(want), 0, want).tobytes()
            assert crtblas._quad_op(4, x).tobytes() == x.astype(np.float64).tobytes()
            assert crtblas._quad_op(3, x.astype(np.float64)).tobytes() == x.astype(np.float64).astype(quad).tobytes()
            assert crtblas._quad_op(5, x).tobytes() == np.abs(x).max(axis=1, keepdims=True).tobytes()
    assert np.isnan(crtblas._quad_op(5, np.array([[math.inf, -math.nan, 1]]).astype(quad))).all()


def test_solve():
    for n in (90, 300):  # only the larger one is computed in threads
        a, b = random_quad(n, n), random_quad(n, 4)
        x = crtblas.solve(a, b)
        assert x.dtype == quad and x.shape == (n, 4)
        assert error(a @ x, b) < 1e-31 * float(np.abs(x).max())
        assert error(crtblas.solve(np.asfortranarray(a), b[:, 1]), x[:, 1]) < 1e-32 * float(np.abs(x).max())
        padded = np.full((2 * n, 3 * n), 99, dtype=quad)
        padded[::2, ::3] = a
        assert error(crtblas.solve(padded[::2, ::3], b), x) < 1e-32 * float(np.abs(x).max())


def test_solve_ill_conditioned():
    a = integer_hilbert(20)  # condition number 2e28
    want = RNG.integers(-9, 10, (20, 3))
    b = a @ want
    assert np.abs(np.linalg.solve(a, b) - want).max() > 1  # FP64 gets no digit right
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for mode in ("fast", "strict"):  # solve always uses "fast"
            with Device(accuracy=mode) as gpu:
                assert error(gpu.solve(a, b), want) < 1e-32

    # Rows and columns of very different size, far outside the range of FP64
    rows = np.ldexp(np.ones((20, 1), dtype=quad), RNG.integers(-3000, 3000, (20, 1)))
    columns = np.ldexp(np.ones(20, dtype=quad), RNG.integers(-3000, 3000, 20))
    x = crtblas.solve(rows * a * columns, rows * b)
    assert error(x * columns[:, None], want) < 1e-32

    tiny = np.ldexp(np.ones((), dtype=quad), -90)  # FP64 rounds the matrix to a singular one
    a = np.ones((2, 2), dtype=quad)
    a[1, 1] += tiny
    assert (crtblas.solve(a, a @ np.array([3, 5]).astype(quad)) == [3, 5]).all()


def exact_solution(a, b):
    """Solve a @ x = b with Gaussian elimination in exact integers (Bareiss). Returns rows of fractions."""
    m, last = [], 1
    for row in np.hstack([a, b]):
        ratios = [value.as_integer_ratio() for value in row]
        unit = max(denominator for _, denominator in ratios)  # all of them are powers of two
        m.append([numerator * (unit // denominator) for numerator, denominator in ratios])
    for k in range(len(m)):
        pivot = next(i for i in range(k, len(m)) if m[i][k])
        m[k], m[pivot] = m[pivot], m[k]
        for i in range(len(m)):
            if i != k:
                m[i] = [(m[k][k] * x - m[i][k] * y) // last for x, y in zip(m[i], m[k])]
        last = m[k][k]
    return [[Fraction(x, last) for x in row[len(m):]] for row in m]


def test_solve_exact():
    n = 24
    i = np.arange(n).astype(quad)
    ten = np.array(["10"], dtype=quad)

    def rotation():
        return np.linalg.qr(RNG.normal(size=(n, n)))[0].astype(quad)

    matrices = [(rotation() * ten ** (-k * i / (n - 1))) @ rotation() for k in (0, 10, 15, 20, 25, 30)]
    matrices.append(((i[:, None] + 1) / n) ** i)  # Vandermonde matrix
    matrices.append(np.exp(-(((i[:, None] - i) / 3) ** 2)))  # Gaussian kernel
    matrices.append((np.eye(n) - np.tril(np.ones((n, n)), -1)).astype(quad))  # LU of this one with ones in the last
    matrices[-1][:, -1] = 1  # column has the largest possible growth of rounding errors
    matrices.append(random_quad(n, n))
    matrices[-1][1] = matrices[-1][0] + matrices[-1][1] * ten**-25  # two almost equal rows
    for number, a in enumerate(matrices):
        # Solutions of ordinary size, and very large ones
        b = np.hstack([a.sum(axis=1)[:, None], a @ random_quad(n, 1), random_quad(n, 1), np.eye(n)[:, -1:]])
        want = exact_solution(a, b)
        got = [[Fraction(*value.as_integer_ratio()) for value in row] for row in crtblas.solve(a, b)]
        for x, y in zip(zip(*got), zip(*want)):
            relative = max(abs(p - q) for p, q in zip(x, y)) / max(map(abs, y))
            assert relative < 2e-34, f"matrix {number}: relative error {float(relative):.1e}"


def test_solve_special():
    assert crtblas.solve([[2]], [6])[0] == 3
    assert (crtblas.solve(np.eye(5)[::-1], np.zeros((5, 2))) == 0).all()
    assert crtblas.solve(np.zeros((0, 0)), np.zeros(0)).shape == (0,)
    assert crtblas.solve(np.eye(3), np.zeros((3, 0))).shape == (3, 0)
    assert (crtblas.solve(np.diag([2, 4, 8]), np.ones((3, 2100))) == [[1 / 2], [1 / 4], [1 / 8]]).all()
    singular = RNG.integers(-9, 10, (30, 30))
    singular[-1] = singular[0] + singular[1]
    i = np.arange(30).astype(quad)
    hilbert = 1 / (i[:, None] + i + 1)  # condition number above 1e40
    for a in (singular, singular.T, np.ones((3, 3)), np.zeros((2, 2)), hilbert):
        for b in (np.arange(len(a)), a.sum(axis=1)):  # systems without and with a solution
            raises(np.linalg.LinAlgError, "ingular", crtblas.solve, a, b)
    raises(ValueError, "square", crtblas.solve, np.ones((2, 3)), np.ones(2))
    raises(ValueError, "do not match", crtblas.solve, np.eye(3), np.ones(2))
    raises(ValueError, "2-dimensional", crtblas.solve, np.eye(3), np.ones((3, 1, 1)))
    raises(TypeError, "only real", crtblas.solve, np.eye(3), np.ones(3) * 1j)
    raises(CrtblasError, "NaN", crtblas.solve, np.eye(3), np.full(3, np.nan))


def test_threads():
    jobs = [(random_quad(50, 50), random_quad(50, 50)) for _ in range(8)]
    device = Device()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda ab: device.matmul(*ab), jobs))
    assert all(error(got, a @ b) < 1e-32 for got, (a, b) in zip(results, jobs))


def _use_in_child(inherited):
    raises(CrtblasError, "fork", inherited.matmul, np.eye(2), np.eye(2))
    inherited.close()
    raises(CrtblasError, "fork", Device().eigh, np.eye(2))


def test_fork():
    device = Device()
    device.eigh(np.eye(2))
    context = multiprocessing.get_context("fork")
    with device._lock:  # as if another thread were in the middle of a call
        child = context.Process(target=_use_in_child, args=(device,))
        child.start()
    child.join(timeout=20)
    assert child.exitcode == 0


def test_interrupt():
    # Ctrl-C that arrives just before the FP64 callback starts: ctypes drops the exception.
    original, crtblas._FP64_EIGH = crtblas._FP64_EIGH, lambda _: original(lambda *_: None)
    try:
        raises(KeyboardInterrupt, "", crtblas.eigh, np.eye(5))
    finally:
        crtblas._FP64_EIGH = original


def test_device_arrays():
    with Device() as gpu:
        for dtype, tol in ((np.float64, 1e-12), (quad, 1e-32)):
            a = RNG.uniform(-1, 1, (37, 41)).astype(dtype) if dtype == np.float64 else random_quad(37, 41)
            b = RNG.uniform(-1, 1, (41, 29)).astype(dtype) if dtype == np.float64 else random_quad(41, 29)
            da = gpu.upload(a)
            db = gpu.upload(b)
            dc = gpu.matmul(da, db)
            assert isinstance(dc, crtblas.DeviceArray) and dc.shape == (37, 29) and dc.dtype == dtype
            assert error(dc.to_numpy(), a @ b) < tol

            # Reusable output buffer and zero-copy .T transpose + A == B aliasing (da.T @ da)
            gram = gpu.empty((41, 41), dtype=dtype)
            res = gpu.matmul(da.T, da, out=gram)
            assert res is gram
            assert error(gram.to_numpy(), a.T @ a) < tol
            assert error(da.T.to_numpy(), a.T) == 0

            # Multi-step chain stays on GPU
            chain = gpu.matmul(dc, dc.T)
            assert error(chain.to_numpy(), (a @ b) @ (a @ b).T) < tol * 100

            # In-place upload overwrite
            b2 = -b
            db.upload(b2)
            assert error(gpu.matmul(da, db).to_numpy(), a @ b2) < tol

            # Error guards: mixed host/device, aliasing out, closed buffer
            raises(TypeError, "DeviceArray", gpu.matmul, da, b)
            raises(ValueError, "alias", lambda: gpu.matmul(gram, gram, out=gram))
            raises(ValueError, "alias", lambda: gpu.matmul(gpu.empty((41, 41), dtype=dtype), gram.T, out=gram))
            da.close()
            raises(CrtblasError, "closed", da.to_numpy)

        # Device.close() automatically frees any still-open DeviceArrays
        leaked = gpu.upload(np.eye(4))
    raises(CrtblasError, "closed", leaked.to_numpy)


@contextlib.contextmanager
def time_limit(seconds):
    """End the whole process if the block hangs: the garbage collector tests could wait for a lock forever."""
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


class Cycle:
    """Keeps objects alive until the garbage collector finds the reference cycle."""

    def __init__(self, *objects):
        self.objects, self.me = objects, self


@contextlib.contextmanager
def recorded_frees():
    """List the native free calls: a buffer handle for each buffer, "device" for a context."""
    original, calls = crtblas._lib, []

    class Recorder:
        def __getattr__(self, name):
            return getattr(original, name)

        def crtblas_buf_free(self, ctx, buf):
            calls.append(buf)
            original.crtblas_buf_free(ctx, buf)

        def crtblas_destroy(self, ctx):
            calls.append("device")
            original.crtblas_destroy(ctx)

    crtblas._lib = Recorder()
    try:
        yield calls
    finally:
        crtblas._lib = original


def test_garbage_collection_during_a_call():
    original = np.linalg.eigh

    def collecting(block):
        gc.collect()
        return original(block)

    with time_limit(60), Device() as gpu:
        with recorded_frees() as calls:
            array = gpu.upload(np.eye(4))
            buf = array._buf
            Cycle(array)
            del array
            np.linalg.eigh = collecting
            try:
                assert (gpu.eigh(np.eye(5)).eigenvalues == 1).all()
            finally:
                np.linalg.eigh = original
            assert calls == [buf]  # freed as soon as the call ended
        threshold = gc.get_threshold()
        gc.set_threshold(50)  # the collector starts by itself, at any point of these calls
        try:
            for _ in range(300):
                array = gpu.upload(np.eye(2))
                Cycle(array)
                gpu.matmul(array, array)
        finally:
            gc.set_threshold(*threshold)
        gpu2 = Device()
        with gpu2._context():
            gpu2.__del__()  # must neither wait nor destroy the context that is in use
            assert gpu2._ctx
        assert not gpu2._ctx


def test_garbage_collection_of_a_device():
    gc.collect()  # leftovers of other tests
    with time_limit(60), recorded_frees() as calls:
        gpu = Device()
        arrays = [gpu.upload(np.eye(4)) for _ in range(4)]
        arrays[0].close()
        bufs = [array._buf for array in arrays[1:]]
        Cycle(gpu, arrays)
        del gpu, arrays
        gc.collect()
        assert sorted(calls[1:-1]) == sorted(bufs) and calls[-1] == "device"


def test_close_just_before_a_call():
    # As if another thread closed the array while this one waits for the lock.
    with Device() as gpu:
        original = gpu._context
        for use in (
            lambda array: array.to_numpy(),
            lambda array: array.upload(np.eye(4)),
            lambda array: gpu.matmul(array, other),
            lambda array: gpu.matmul(other, array.T),
            lambda array: gpu.matmul(other, other, out=array),
        ):
            array, other = gpu.upload(np.eye(4)), gpu.upload(np.eye(4))
            out = gpu.empty((4, 4))
            gpu._context = lambda: (array.close(), original())[1]
            try:
                raises(CrtblasError, "this DeviceArray is closed", use, array)
            finally:
                gpu._context = original
            assert (gpu.matmul(other, other, out=out).to_numpy() == np.eye(4)).all()  # the device still works


def test_close():
    with Device() as device:
        assert device.matmul(np.eye(2), np.eye(2))[0, 0] == 1
    device.close()
    raises(CrtblasError, "closed", device.matmul, np.eye(2), np.eye(2))
    raises(CrtblasError, "closed", device.eigh, np.eye(2))
    raises(CrtblasError, "closed", device.solve, np.eye(2), np.ones(2))


def test_examples():
    # The scripts end with their own assertions.
    subprocess.run([sys.executable, REPO / "examples/quickstart.py"], check=True, timeout=60, capture_output=True)
    subprocess.run([sys.executable, REPO / "examples/tunnel.py", "384"], check=True, timeout=60, capture_output=True)
    subprocess.run([sys.executable, REPO / "examples/scattering.py"], check=True, timeout=60, capture_output=True)


def test_scattering():
    sys.path.insert(0, str(REPO / "examples"))
    import scattering
    from scattering import Integrals, Scatterer, TMatrix, divide, spheroid

    # Size, m, extinction and scattering of spheres, from Mie theory with 60 digits.
    spheres = [
        (1e-3, 1.311, 3.129334888057248e-19, 3.129334888057248e-19),
        (3, 1.311, 44.182378605691945, 44.182378605691945),
        (10, 1.5 + 0.1j, 772.7659853566113, 388.03199742831083),
    ]
    # Shape, axis ratio, size, m, accuracy, amplitude matrix, its tolerance, extinction and scattering. They come from
    # the FP128 program amplq.lp.f of NASA GISS.
    ice = [[-0.3889430 + 0.0419028j, -1.2040362 + 2.5512447j], [-0.7143417 - 0.2599314j, -1.4532713 + 2.1801905j]]
    dust = [[1.7958229 - 0.4948010j, 1.3401494 + 0.3505259j], [-0.6493574 + 0.2117759j, 3.1443356 - 0.0107603j]]
    water = [[0.5572039 - 0.9275731j, -0.2470824 - 0.5107767j], [-0.4505655 + 0.8473337j, -0.4168593 - 0.3090724j]]
    particles = [
        (Scatterer.SHAPE_SPHEROID, 3, 20, 1.311, 1e-6, ice, 1e-5, 3315.6800973, 3315.6800973),
        (Scatterer.SHAPE_CYLINDER, 0.5, 5, 1.5 + 0.02j, 1e-3, dust, 1e-2, 322.68677, 288.40710),
        (Scatterer.SHAPE_SPHEROID, 3, 3, 7.99 + 2.21j, 1e-5, water, 1e-5, 86.747856, 62.893921),
    ]
    unit = 2 * math.pi  # with this wavelength, sizes are in units of wavelength / 2 pi
    with Device() as gpu:
        for size, m, *expected in spheres:
            t = Scatterer(gpu, radius=size, wavelength=unit, m=m)
            assert np.allclose(t.random_cross_sections(), expected, rtol=1e-6, atol=0), (size, m)
        for shape, ratio, size, m, accuracy, s, tolerance, *expected in particles:
            t = Scatterer(gpu, shape=shape, axis_ratio=ratio, radius=size, wavelength=unit, m=m, ddelt=accuracy)
            t.set_geometry((50, 70, 10, 80, 30, 40))
            assert error(t.get_S(), np.array(s)) < tolerance and t.tmatrix.error < 2 * accuracy, (shape, size)
            assert np.allclose(t.random_cross_sections(), expected, rtol=accuracy, atol=0), (shape, size)
        s, z = t.get_SZ()
        assert np.isclose(z[0, 0], (np.abs(s) ** 2).sum() / 2)

        # A tiny needle, against the closed formula for particles much smaller than the wavelength
        needle = Scatterer(gpu, axis_ratio=0.05, radius=1e-4, wavelength=unit, m=1.78 + 0.003j)
        e, eps = math.sqrt(1 - 0.05**2), (1.78 + 0.003j) ** 2 - 1
        along = 0.05**2 / e**2 * (math.atanh(e) / e - 1)
        s = [1e-12 / 3 * eps / (1 + x * eps) for x in (along, (1 - along) / 2)]
        assert np.allclose(np.abs(np.diag(needle.get_S())), np.abs(s), rtol=1e-5, atol=0)

        # The waves inside of a metal sphere leave the range of FP64. The values are those of Mie theory.
        t = Scatterer(gpu, radius=8, wavelength=unit, m=25 + 90j)
        assert np.allclose(t.random_cross_sections(), (421.604, 418.087), rtol=1e-5)
        try:
            t.eps = 2  # an old name of axis_ratio in pytmatrix
            raise AssertionError("no error for an unknown setting")
        except AttributeError:
            pass

        # The error of particles with edges falls slowly. With orders 51, 61 and 71, the program of NASA gives 1.06335,
        # 1.06387 and 1.06424 for the extinction of this cylinder, so the exact value is about 1.066.
        t = Scatterer(gpu, shape=-2, axis_ratio=0.5, radius=0.5, wavelength=unit, m=3.1 + 1.7j, ddelt=3e-3)
        assert abs(t.random_cross_sections()[0] / 1.066 - 1) < 5e-3

        # The products must be as good as those of NumPy in FP128, although entries of the factors differ by 2^133.
        surface = spheroid(80, *np.array([10, 1]).astype(quad))
        t, reference = (TMatrix.solve(Integrals(x, surface, 1.5 + 0.1j, 40).groups(1), 1, 32)[0] for x in (gpu, np))
        assert error(t, reference) < 3e-8

        # A system that is too ill-conditioned for FP64. The exact solution x consists of small integers.
        i = np.arange(12)
        h = (math.lcm(*range(1, 24)) // (i[:, None] + i + 1)).astype(quad)
        x, y = (i[:, None] - i).astype(quad), (i[:, None] * i % 7).astype(quad)
        p, q = np.stack([x @ h - y @ h[::-1], x @ h[::-1] + y @ h]), np.stack([h, h[::-1]])
        assert error(divide(p, q, gpu), x.astype(np.float64) + 1j * y.astype(np.float64)) < 1e-14
        assert error(divide(p, q), x.astype(np.float64) + 1j * y.astype(np.float64)) > 1e-3

        # If FP64 cannot solve the systems, the program must use the FP128 solver.
        def only_fp128(p, q, gpu=None):
            if gpu is None:
                raise np.linalg.LinAlgError
            return divide(p, q, gpu)

        t, expected = (Scatterer(gpu, wavelength=unit, m=8 + 2j, axis_ratio=2) for _ in range(2))
        with mock.patch.object(scattering, "divide", only_fp128):
            assert t.tmatrix.error < 1e-3
        assert np.allclose(t.random_cross_sections(), expected.random_cross_sections(), rtol=1e-3, atol=0)

        # The average over all orientations, from the T-matrix and from S for many orientations.
        t = Scatterer(gpu, radius=2, wavelength=unit, m=1.5 + 0.02j, axis_ratio=2, thet0=0, thet=0, phi=0, n_beta=12)
        t.or_pdf = lambda beta: math.sin(math.radians(beta))
        t.orient = lambda t: np.average([t.get_SZ_single(beta=b)[0] for b in t.beta_p], axis=0, weights=t.beta_w)
        assert np.isclose(unit * np.trace(t.get_SZ()).imag, t.random_cross_sections()[0], rtol=1e-6)

        raises(ArithmeticError, "FP128 is not enough", Scatterer(gpu, axis_ratio=8, m=1.5, ddelt=1e-14).get_S)
        raises(ValueError, "imaginary part", Scatterer(gpu, m=1.5 - 0.1j).get_S)
        raises(TypeError, "axis", lambda: Scatterer(gpu, axis=2))


def test_crtblas_run():
    if sys.platform != "linux":
        return

    def run(*args, **env):
        env = os.environ | {"CRTBLAS_MIN_OPS": "1000", "CRTBLAS_MIN_AI": "0"} | env
        return subprocess.run([sys.executable, "-m", "crtblas_run", *args], env=env, capture_output=True, text=True, timeout=60)

    # A process started by the program uses the GPU as well.
    product = "import numpy as np; a = np.eye(50) / 3; b = a.copy(); print((a @ b)[0, 0] == 1 / 3 * (1 / 3), (a.T @ a)[0, 1])"
    script = f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', {product!r}]) + 5)"
    res = run("-v", "-a", "strict", sys.executable, "-c", script)
    assert (res.returncode, res.stdout) == (5, "True 0.0\n"), res
    assert "accuracy=strict" in res.stderr and "dgemm(50x50x50)" in res.stderr and "dsyrk(50x50x50)" in res.stderr, res
    # The options after the command belong to it, and other preloaded libraries stay.
    res = run("sh", "-c", "echo $LD_PRELOAD $0", "-v", LD_PRELOAD="libc.so.6")
    assert res.stdout.endswith("libcrtblas_shim.so:libc.so.6 -v\n"), res
    res = run("-d", "no such device", "sh", "-c", "echo $LD_PRELOAD")
    assert res.stdout == "\n" and "Running on the CPU" in res.stderr and "'no such device'" in res.stderr, res
    assert run("no-such-command").returncode == 127
    assert run().returncode == 2


def spd_exact(n, extra=0):
    """The Hilbert matrix with exact fractions, scaled to whole numbers, and x = 1, -2, 3, ..."""
    scale = math.lcm(*range(1, 2 * n))
    a = np.array([[scale // (i + j + 1) for j in range(n)] for i in range(n)], dtype=object)
    x = np.array([(-1) ** i * (i + 1) for i in range(n)], dtype=object)
    return a, x


def test_solve_spd_hilbert():
    # Condition numbers: 1e13, 1e58, 1e149. The sizes test one block, a full one, and several with padding.
    for n, bits, good in (10, 64, 15), (40, 256, 60), (100, 1024, 480):
        a, x = spd_exact(n)
        got = crtblas.solve_spd(a, a @ x, bits)
        assert got.shape == (n,)
        assert max(abs(g - int(w)) for g, w in zip(got, x)) < 2.0**-good, (n, bits)
    a, x = spd_exact(100)
    for bits in 64, 128, 256, 400:
        raises(np.linalg.LinAlgError, f"too close to it for {bits} bits", crtblas.solve_spd, a, a @ x, bits)


def test_solve_spd_residual():
    """Sizes with many blocks: b - a @ x with exact whole numbers."""
    for n, bits in (64, 128), (65, 256), (200, 512), (321, 192):
        f = RNG.integers(-(2**20), 2**20, (n, n + 5)).astype(object)
        a = (f @ f.T).astype(object)
        b = RNG.integers(-(2**40), 2**40, (n, 3)).astype(object)
        got = crtblas.solve_spd(a, b, bits)
        shift = bits + 100
        whole = np.array([[int(v._mpf_[1]) * (-1) ** v._mpf_[0] * 2 ** (v._mpf_[2] + shift) if v else 0 for v in row] for row in got], dtype=object)
        rest = (b * 2**shift - a @ whole).ravel()
        size = max(map(abs, (a @ np.abs(whole)).ravel()))
        assert max(map(abs, rest)) * 2 ** (bits - 12) < size, (n, bits)


def test_solve_spd_changing_bits():
    """Every change of bits replaces a pipeline on the GPU, more often here than there is room for old ones."""
    f = RNG.integers(-9, 10, (70, 73)).astype(float)
    a, b = f @ f.T, np.ones(70)
    want = {}
    for bits in 128, 256, 512:
        with Device() as device:
            want[bits] = device.solve_spd(a, b, bits)
    with Device() as device:
        for bits in (128, 256, 512, 256) * 4:
            assert (device.solve_spd(a, b, bits) == want[bits]).all(), bits


def test_solve_spd_numbers():
    import mpmath

    f = RNG.uniform(-1, 1, (90, 90))
    a, b = f @ f.T + np.eye(90), RNG.uniform(-1, 1, (90, 2))
    a = np.tril(a) + np.tril(a, -1).T
    want = crtblas.solve_spd(a, b)
    assert np.abs(want.astype(float) - np.linalg.solve(a, b)).max() < 1e-12
    mpf = np.vectorize(mpmath.mpf, otypes=[object])
    scale = 2.0 ** RNG.integers(-400, 400, 90)  # exact, and changes no bit of the solution
    for matrix, right in (
        (a.astype(quad), b.astype(quad)),
        (a.astype(object), b.astype(object)),
        (mpf(a), mpf(b)),
        (mpmath.matrix(a.tolist()), mpmath.matrix(b.tolist())),
        (np.asfortranarray(a), b[::1]),
        (np.tril(a) + np.triu(np.full((90, 90), 7.0), 1), b),  # only the lower triangle counts
    ):
        assert (crtblas.solve_spd(matrix, right) == want).all()
    scaled = crtblas.solve_spd(mpf(a) * mpf(scale) * mpf(scale)[:, None], mpf(b) * mpf(scale)[:, None])
    with mpmath.workprec(256):  # otherwise, mpmath rounds the products to 53 bits
        assert (scaled * mpf(scale)[:, None] == want).all()
    assert (crtblas.solve_spd(a, b[:, 1]) == want[:, 1]).all()

    # 1 / 3 with every number of bits, the numbers in quad that need care, and whole numbers
    for bits in range(64, 1025, 60):
        got = crtblas.solve_spd([[3]], [1], bits)[0]
        assert abs(Fraction(int(got._mpf_[1])) * Fraction(2) ** got._mpf_[2] - Fraction(1, 3)) < Fraction(1, 2 ** (bits + 1))
    texts = ["1", "-1", "0", "-0.0", "3.3621e-4932", "-1.1897e4932", "-18446744073709551616", "-6.5e-4966"]
    got = crtblas.solve_spd([[1]], np.array([texts], dtype=quad))[0]
    assert got[-1] == mpmath.ldexp(-1, -16494)  # the smallest number in FP128
    with mpmath.workprec(256):
        for g, text in zip(got[:-1], texts):
            w = mpmath.mpf(text)
            assert g == w or abs(g / w - 1) < 1e-30, (g, text)
    assert crtblas.solve_spd(np.eye(2, dtype=np.uint64), np.array([2**63, 1], dtype=np.uint64))[0] == 2**63
    assert crtblas.solve_spd(np.zeros((0, 0)), np.zeros(0)).shape == (0,)


def test_solve_spd_errors():
    a = np.eye(70)
    a[69, 69] = -1
    raises(np.linalg.LinAlgError, "not positive definite", crtblas.solve_spd, a, np.ones(70))
    a[69, 69] = 1
    a[69, 0] = 2
    raises(np.linalg.LinAlgError, "not positive definite", crtblas.solve_spd, a, np.ones(70))
    a[69, 0] = 1
    raises(np.linalg.LinAlgError, "singular", crtblas.solve_spd, a, np.ones(70))
    # Indefinite, with a tiny pivot. The next row then has numbers that are far too large.
    for n, k in (3, 0), (11, 5), (130, 5), (130, 100):
        for power in range(8, 53, 2):
            a = np.eye(n)
            a[k + 1, k] = 1 - 2.0**-power
            a[n - 1, k + 1] = 0.3
            raises(np.linalg.LinAlgError, "not positive definite", crtblas.solve_spd, a, np.ones(n))
    raises(CrtblasError, "NaN", crtblas.solve_spd, [[1.0]], [np.inf])
    raises(CrtblasError, "NaN", crtblas.solve_spd, np.array([["nan"]], dtype=quad), [1.0])
    raises(TypeError, "complex", crtblas.solve_spd, np.eye(2) * 1j, np.ones(2))
    raises(TypeError, "Fraction", crtblas.solve_spd, [[Fraction(1, 3)]], [1])
    raises(ValueError, "bits", crtblas.solve_spd, np.eye(2), np.ones(2), 2000)
    raises(ValueError, "do not match", crtblas.solve_spd, np.eye(2), np.ones(3))
    raises(ValueError, "square", crtblas.solve_spd, np.ones((2, 3)), np.ones(2))


def test_docs_show_the_real_quickstart():
    assert (REPO / "examples/quickstart.py").read_text() in (REPO / "docs/python.md").read_text()


def main():
    print(f"Device: {Device().info.name}")
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, function in tests:
        function()
        print(f"PASS {name}")
    print("ALL PYTHON PACKAGE TESTS PASS")


if __name__ == "__main__":
    main()
