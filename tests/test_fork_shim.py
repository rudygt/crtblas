#!/usr/bin/env python3
"""Test LD_PRELOAD BLAS shim safety across multiprocessing fork() and multithreading."""

import concurrent.futures
import multiprocessing as mp
import numpy as np


def child_work(q):
    rng = np.random.default_rng(7)
    A = rng.standard_normal((768, 768))
    B = rng.standard_normal((768, 768))
    C = A @ B
    err = abs(C[0, 0] - float(np.dot(A[0], B[:, 0])))
    q.put(err)


def thread_work(seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((640, 640))
    B = rng.standard_normal((640, 640))
    C = A @ B
    return abs(C[10, 20] - float(np.dot(A[10], B[:, 20])))


def main():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((768, 768))
    B = rng.standard_normal((768, 768))
    # 1. Trigger GPU offload in parent BEFORE fork
    C = A @ B
    assert abs(C[0, 0] - float(np.dot(A[0], B[:, 0]))) < 1e-11

    # 2. Fork a child process — child must cleanly fall back to CPU BLAS without crashing
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=child_work, args=(q,))
    p.start()
    p.join(timeout=15)
    assert p.exitcode == 0, f"Forked child exited with {p.exitcode}"
    child_err = q.get(timeout=5)
    assert child_err < 1e-11, f"Child error too high: {child_err}"
    print(f"Fork child test PASS (err={child_err:.3e})")

    # 3. Concurrent multithreaded matmuls in parent
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        errs = list(ex.map(thread_work, [10, 11, 12, 13]))
    assert max(errs) < 1e-11, f"Thread errors: {errs}"
    print(f"Multithreaded test PASS (max_err={max(errs):.3e})")


if __name__ == "__main__":
    main()
