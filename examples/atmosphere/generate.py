"""Generate one table at a time. Run as python -m examples.atmosphere.generate METHOD."""

import argparse
import csv
import math
import sys
from contextlib import nullcontext
from itertools import product

WAVELENGTHS_NM = (355, 532, 1064)
# Illustrative counts per 100 particles, keyed by equal-volume radius in nm.
COUNTS = {100: 20, 250: 30, 500: 25, 800: 15, 1000: 7, 1300: 3}
AXIS_RATIOS = (0.5, 1, 3)
INDEX = 1.53 + 0.003j
# Requested tolerance and integration density for the in-tree solver.
SETTINGS = {"fp64": (1e-3, 2), "mixed": (1e-3, 2), "tight": (1e-5, 4)}
REFERENCE_RTOL = 1e-8
FIELDS = (
    "wavelength_nm",
    "radius_nm",
    "axis_ratio",
    "status",
    "order_n",
    "points",
    "error_estimate",
    "extinction_nm2",
    "scattering_nm2",
)


def reference(radius, wavelength, ratio):
    """Use Mie theory for spheres and an independent T-matrix implementation otherwise."""
    import scatrs

    x = 2 * math.pi * radius / wavelength
    if ratio == 1:
        result = scatrs.mie.efficiencies(x, INDEX)
        diagnostics = (None, None, None)
    else:
        result = scatrs.tmatrix.efficiencies(x, INDEX, ratio, rtol=REFERENCE_RTOL)
        diagnostics = (int(result.n_terms), int(result.n_theta), float(result.error))
    area = math.pi * radius**2
    return (*diagnostics, area * float(result.q_ext), area * float(result.q_sca))


def generate_local(method, writer, grid):
    import crtblas
    import numpy as np

    from examples import scattering

    class Double:
        matmul = staticmethod(np.matmul)
        solve = staticmethod(np.linalg.solve)

    tolerance, density = SETTINGS[method]
    double = method == "fp64"
    backend = nullcontext(Double()) if double else crtblas.Device(accuracy="fast")
    # The example uses a module-level dtype and caches its integration nodes.
    # Run each method in a separate process, never concurrently in threads.
    with backend as device:
        name = "CPU" if double else device.info.name
        print(method, name, "crtblas", crtblas.__version__, "numpy", np.__version__, file=sys.stderr)
        previous = scattering.quad
        scattering.gauss.cache_clear()
        scattering.quad = np.float64 if double else crtblas.quad
        try:
            for wavelength, radius, ratio in grid:
                particle = scattering.Scatterer(
                    device,
                    wavelength=wavelength,
                    radius=radius,
                    axis_ratio=ratio,
                    m=INDEX,
                    ddelt=tolerance,
                    ndgs=density,
                )
                key = (wavelength, radius, ratio)
                try:
                    ext, sca = particle.random_cross_sections()
                except scattering.ConvergenceError as exc:
                    error = exc.error if math.isfinite(exc.error) else None
                    writer.writerow((*key, "failed", exc.order or None, exc.points, error, "NA", "NA"))
                    print(key, exc, file=sys.stderr)
                    continue
                t = particle.tmatrix
                status = "ok" if t.error <= tolerance else "above_target"
                writer.writerow((*key, status, t.order, t.points, t.error, ext, sca))
        finally:
            scattering.quad = previous
            scattering.gauss.cache_clear()


def generate(method, stream):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS)
    grid = product(WAVELENGTHS_NM, COUNTS, AXIS_RATIOS)
    if method == "reference":
        import scatrs

        print("scatrs", scatrs.__version__, file=sys.stderr)
        for wavelength, radius, ratio in grid:
            writer.writerow((wavelength, radius, ratio, "ok", *reference(radius, wavelength, ratio)))
    else:
        generate_local(method, writer, grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=[*SETTINGS, "reference"])
    generate(parser.parse_args().method, sys.stdout)
