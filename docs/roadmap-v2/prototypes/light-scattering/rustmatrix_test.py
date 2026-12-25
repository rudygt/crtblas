#!/usr/bin/env python3
"""The particles of spheroid.jl in rustmatrix, which computes in FP64. Needs rustmatrix (tested with 2.3.0)."""

import math
import time

from rustmatrix import Scatterer, scatter

for size in (5, 10, 15, 18, 20, 22, 25, 30, 40):
    start = time.perf_counter()
    try:
        particle = Scatterer(radius=size, wavelength=2 * math.pi, m=complex(1.311, 0), axis_ratio=3.0)
        particle.set_geometry((90.0, 90.0, 0.0, 0.0, 0.0, 0.0))
        S = particle.get_S()
        result = f"S_vv {S[0, 0]:.3f}, S_hh {S[1, 1]:.3f}, removed light {scatter.ext_xsect(particle):.6g}"
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # errors in the Rust code are not ordinary exceptions
        result = f"{type(error).__name__}: {error}"
    print(f"size {size:2}: {result}. {time.perf_counter() - start:.2f} s", flush=True)
