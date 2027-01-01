"""The ``crtblas-run`` command: runs any program with its large FP64 matrix products on the GPU.

It is not part of the crtblas package, because importing that also imports numpy-quaddtype, which can take
seconds.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys


def find_problem(shim: str, library: str) -> str | None:
    """Return why the program could not use the GPU. It would run on the CPU without saying so."""
    if any(c in shim for c in " :"):
        return f"cannot preload {shim}, because its path contains a space or a colon"
    if not os.path.exists(shim):
        return f"{shim} is missing"
    try:
        lib = ctypes.CDLL(library)
        lib.crtblas_create.restype = ctypes.c_void_p
        context = lib.crtblas_create(None)
        if context:
            lib.crtblas_destroy(ctypes.c_void_p(context))
            return None
    except OSError:
        pass
    try:
        import crtblas

        crtblas.Device().close()
    except (ImportError, RuntimeError) as error:  # CrtblasError is a RuntimeError
        return str(error)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="crtblas-run",
        usage="crtblas-run [options] command [argument ...]",
        description="Run a program with its large FP64 matrix products on the GPU. It works with programs that load "
        "their BLAS as a shared library, such as NumPy, SciPy and PySCF, and with the programs that they start.",
        epilog="Example: crtblas-run -v python my_script.py",
    )
    parser.add_argument("-d", "--device", help="device index or part of its name (sets CRTBLAS_DEVICE)")
    parser.add_argument(
        "-a", "--accuracy", choices=("fast", "accurate", "strict"),
        help='which products to leave to the CPU, by default those of "accurate" (sets CRTBLAS_ACCURACY)',
    )  # fmt: skip
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="print every product computed on the GPU, and a summary at the end (sets CRTBLAS_VERBOSE)",
    )  # fmt: skip
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the program to run, with its arguments")
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command.pop(0)
    if not args.command:
        parser.error("missing the command to run")
    if sys.platform != "linux":
        parser.exit(1, "crtblas-run: only Linux is supported\n")

    if args.device is not None:
        os.environ["CRTBLAS_DEVICE"] = args.device
    if args.accuracy:
        os.environ["CRTBLAS_ACCURACY"] = args.accuracy
    if args.verbose:
        os.environ["CRTBLAS_VERBOSE"] = "1"

    if os.environ.get("CRTBLAS_DISABLE") != "1":
        package = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crtblas")
        library = os.environ.get("CRTBLAS_LIBRARY") or os.path.join(package, "libcrtblas_eigh.so")
        shim = os.path.join(os.path.dirname(library), "libcrtblas_shim.so")
        if problem := find_problem(shim, library):
            print(f"crtblas-run: {problem}. Running on the CPU.", file=sys.stderr)
        else:
            os.environ["LD_PRELOAD"] = ":".join(filter(None, (shim, os.environ.get("LD_PRELOAD"))))

    try:
        os.execvp(args.command[0], args.command)
    except OSError as error:
        print(f"crtblas-run: {args.command[0]}: {error.strerror}", file=sys.stderr)
        return 127 if isinstance(error, FileNotFoundError) else 126


if __name__ == "__main__":
    sys.exit(main())
