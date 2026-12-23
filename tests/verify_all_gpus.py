#!/usr/bin/env python3
"""Verify bit-exactness of Vulkan crtblas against CPU CRT + exact-rational oracle across GPUs."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import oracle  # noqa: E402


def verify_device(dev_spec: str, M: int, N: int, K: int) -> None:
    A, B = oracle.make_test_matrices(M, N, K, seed=2026)
    cpu_sums, cpu_C = oracle.cpu_ozaki_dgemm(A, B)

    with tempfile.TemporaryDirectory(prefix="crtblas_v_") as tmp:
        d = pathlib.Path(tmp)
        A.tofile(d / "A.f64")
        B.tofile(d / "B.f64")

        cmd = [str(ROOT / "build" / "test_crtblas"), "--verify", dev_spec, str(d), str(M), str(N), str(K)]
        res = subprocess.run(cmd, text=True, capture_output=True)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        res.check_returncode()

        gpu_sums = np.fromfile(d / "sums_gpu.i32", dtype=np.int32).reshape(16, M, N)
        gpu_C = np.fromfile(d / "C_gpu.f64", dtype=np.float64).reshape(M, N)

    sum_mismatches = int(np.count_nonzero(gpu_sums != cpu_sums))
    # Bit-exact FP64 comparison (treating +0.0 and -0.0 via view/equality)
    bit_mismatches = int(np.count_nonzero(gpu_C != cpu_C))
    raw_bit_diff = int(np.count_nonzero(gpu_C.view(np.uint64) != cpu_C.view(np.uint64)))

    samples = [(0, 0), (1, 0), (0, 1)] + [
        (i, j) for i in range(0, M, max(1, M // 8)) for j in range(0, N, max(1, N // 8))
    ]
    e_gpu = oracle.rational_dot_error(A, B, gpu_C, samples)
    e_np = oracle.rational_dot_error(A, B, A @ B, samples)

    print(
        f"  Oracle check ({M}x{N}x{K}): "
        f"raw_i32_mismatches={sum_mismatches}/{gpu_sums.size}, "
        f"fp64_value_mismatches={bit_mismatches}/{gpu_C.size} (raw_bits_diff={raw_bit_diff}), "
        f"cancel={gpu_C[0,0]}, zero={gpu_C[1,0]}, "
        f"rational_err(2^-53): GPU={e_gpu['max_norm_err_2m53']:.4f} vs NumPy={e_np['max_norm_err_2m53']:.4f}"
    )
    assert sum_mismatches == 0, f"Raw INT32 sum mismatch on {dev_spec}!"
    assert bit_mismatches == 0, f"FP64 reconstruction mismatch on {dev_spec}!"
    assert raw_bit_diff == 0, f"Raw FP64 bit difference (e.g. -0.0 vs +0.0) on {dev_spec}: {raw_bit_diff}!"


def main() -> None:
    devices = sys.argv[1:] if len(sys.argv) > 1 else ["1080", "4070", "radv"]
    for dev in devices:
        print(f"\n--- Verifying device: {dev} ---")
        verify_device(dev, 128, 128, 256)
        verify_device(dev, 192, 160, 512)
        # N % 4 = 1, 2, 3: raw sums are stored with a padded row stride
        for N in (53, 54, 55):
            verify_device(dev, 67, N, 72)
    print("\nALL DEVICES BIT-EXACT PASS!")


if __name__ == "__main__":
    main()
