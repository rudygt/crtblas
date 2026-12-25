#!/usr/bin/env python3
"""Checks and comparisons for bigint_bench.

  bigint_check.py check <file> <N>              every result in a file of bigint_bench, against Python's integers
  bigint_check.py flint <N> <bits> <threads>    time of the same product with FLINT on the CPU. Needs python-flint
"""
import random
import sys
import time


def check(name, n):
    lines = open(name).read().splitlines()
    a, b = ([int(x, 16) for x in lines[i * n * n:(i + 1) * n * n]] for i in (0, 1))
    wrong = 0
    for e, line in enumerate(lines[2 * n * n:]):
        i, j = divmod(e, n)
        result = sum(int(d) << 30 * w for w, d in enumerate(line.split()))
        wrong += result != sum(a[i * n + k] * b[j * n + k] for k in range(n))
    print(f"N = {n}, numbers with up to {max(x.bit_length() for x in a)} bits: {wrong} of {n * n} results wrong")
    return wrong


def flint(n, bits, threads):
    import flint as library
    library.ctx.threads = threads
    rng = random.Random(1)
    numbers = lambda: [rng.getrandbits(bits) * rng.choice((-1, 1)) for _ in range(n * n)]
    a, b = library.fmpz_mat(n, n, numbers()), library.fmpz_mat(n, n, numbers())
    seconds = []
    for _ in range(2 if n >= 1024 else 5):
        start = time.perf_counter()
        a * b
        seconds.append(time.perf_counter() - start)
    print(f"FLINT {library.__FLINT_VERSION__}, N = {n}, {bits} bits, {threads} threads: {min(seconds):.2f} s = "
          f"{2e-9 * n ** 3 / min(seconds):.2f} GFLOPS")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], int(sys.argv[3])) != 0)
    if len(sys.argv) == 5 and sys.argv[1] == "flint":
        sys.exit(flint(*map(int, sys.argv[2:])))
    sys.exit(__doc__)
