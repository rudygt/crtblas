"""Compare computed light scattering by feldspar dust with laboratory measurements (Volten et al., 2001).

    python -m examples.atmosphere.feldspar compute mixed build/feldspar 1 1.5 2 3
    python -m examples.atmosphere.feldspar compute fp64 build/feldspar 1 1.5 2 3
    python -m examples.atmosphere.feldspar compare build/feldspar FOLDER_WITH_MEASUREMENTS

The measurements are from the Granada-Amsterdam light scattering database, https://scattering.iaa.es. If you use them,
cite Volten et al., JGR 106, 17375 (2001) and Munoz et al., JQSRT 331, 109252 (2025).
"""

import sys
import time
from pathlib import Path

import numpy as np

WAVELENGTH = 0.6328  # micrometers, like all lengths here
INDEX = 1.55 + 0.001j  # the database estimates 1.5 to 1.6 and 0.00001 to 0.001
ANGLES = np.array([*range(5, 171, 5), 171, 172, 173])
LOG_RADII = np.round(np.arange(-1.12, 0.781, 0.02), 2)  # of the sphere with the same surface
ELEMENTS = [(0, 0), (0, 1), (1, 1), (2, 2), (2, 3), (3, 3)]


def compute(method, folder, ratio, index=INDEX, log_radii=LOG_RADII):
    """Average over all orientations for one shape and all sizes. Sizes without a result are NaN."""
    try:
        import scattering
    except ImportError:
        from examples import scattering
    import crtblas

    class Double:
        matmul, solve = staticmethod(np.matmul), staticmethod(np.linalg.solve)

    if method == "fp64":
        scattering.quad = np.float64
    gpu = Double() if method == "fp64" else crtblas.Device()
    matrices = np.full((len(log_radii), len(ANGLES), 6), np.nan)
    sections, errors, failures = np.full((len(log_radii), 2), np.nan), np.full(len(log_radii), np.nan), 0
    start = time.perf_counter()
    for i, log_radius in enumerate(log_radii):
        dust = scattering.Scatterer(gpu, radius=10**log_radius, wavelength=WAVELENGTH, m=index, axis_ratio=ratio)
        dust.radius_type = dust.RADIUS_EQUAL_AREA
        try:
            sections[i] = dust.random_cross_sections()
            errors[i] = dust.tmatrix.error
            z = dust.random_phase_matrices(ANGLES)
            matrices[i] = np.stack([z[:, j, k] for j, k in ELEMENTS], axis=1)
            failures = 0
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            print(f"{method} {ratio:.4g}: radius {10**log_radius:.2f}: {error}", flush=True)
            failures += 1
            if failures == 3:  # larger ones fail, too
                break
    Path(folder).mkdir(parents=True, exist_ok=True)
    name = Path(folder) / f"{method}_{ratio:.4f}_{index.real:g}_{index.imag:g}.npz"
    np.savez(name, log_radii=log_radii, matrices=matrices, sections=sections, errors=errors, ratio=ratio)
    done = np.isfinite(errors).sum()
    print(f"{method} {ratio:.4g}: {done} of {len(log_radii)} sizes, {time.perf_counter() - start:.0f} s", flush=True)


def table(path, columns):
    """The rows of a table from the database that have the right number of columns."""
    rows = [line.split() for line in Path(path).read_text(encoding="latin-1").splitlines()]
    numbers = [row for row in rows if len(row) == columns and row[0].lstrip("-")[0].isdigit()]
    return np.array(numbers, dtype=float)


def average(result, sizes, keep=None):
    """The mean phase matrix over the measured sizes, and how much of the surface of the dust has a result."""
    done = np.isfinite(result["errors"]) if keep is None else keep
    surface = np.interp(result["log_radii"], sizes[:, 0], sizes[:, 2])
    number = surface / 10 ** (2 * result["log_radii"])
    return np.tensordot(number[done], result["matrices"][done], 1), surface[done].sum() / np.trapezoid(
        sizes[:, 2], sizes[:, 0]
    ) * (result["log_radii"][1] - result["log_radii"][0])


def curves(matrix):
    """The six measured curves: F11 relative to 30 degrees, -F12 / F11, and the others divided by F11.

    F34 has the opposite sign in the database, also for its water droplets, which Mie theory describes well.
    """
    f = matrix / matrix[:, :1]
    return np.column_stack([matrix[:, 0] / matrix[ANGLES == 30, 0], -f[:, 1], f[:, 2:4], -f[:, 4], f[:, 5]])


def difference(a, b):
    """The difference between curves. For F11 it is the one of the logarithms to base 10."""
    return np.column_stack([np.log10(a[:, 0] / b[:, 0]), a[:, 1:] - b[:, 1:]])


def compare(folder, data):
    """Print how far the curves of each shape and of mixtures are from the measured ones.

    data is a folder with size_feldspar.txt and matrix_feldspar_633nm.txt from the database.
    """
    from scipy.optimize import least_squares

    sizes = table(Path(data) / "size_feldspar.txt", 4)
    measured = table(Path(data) / "matrix_feldspar_633nm.txt", 13)
    assert np.array_equal(measured[:, 0], ANGLES)
    lab, uncertainty = measured[:, 1::2], measured[:, 2::2]

    def show(name, a, b=lab):
        print(f"{name:42}", *(f"{x:6.3f}" for x in np.sqrt((difference(a, b) ** 2).mean(axis=0))))

    print(f"{'Root mean square difference':42}", *(f"{x:>6}" for x in ("lg F11", "F12", "F22", "F33", "F34", "F44")))
    everything, without = {}, {}
    for path in sorted(Path(folder).glob(f"mixed_*_{INDEX.real:g}_{INDEX.imag:g}.npz")):
        result, fp64 = np.load(path), np.load(path.with_name(path.name.replace("mixed", "fp64")))
        ratio = float(result["ratio"])
        everything[ratio], share = average(result, sizes)
        both = np.isfinite(result["errors"]) & np.isfinite(fp64["errors"])
        without[ratio], fp64_share = average(result, sizes, both)
        show(f"axis ratio {ratio:.2f}, {share:4.0%} (FP64 {fp64_share:4.0%})", curves(everything[ratio]))
    shapes = [ratio for ratio in everything if ratio != 1]
    mixtures, fits = [], []
    for name, parts in ("all sizes", everything), ("sizes that work in FP64", without):
        parts = np.array([parts[ratio] for ratio in shapes])
        mixtures.append(curves(parts.sum(axis=0)))
        show(f"equal mixture, {name}", mixtures[-1])

        def residual(root, parts=parts):
            return difference(curves(np.tensordot(root**2, parts, 1)), lab).ravel()

        starts = [np.ones(len(shapes)), *(np.eye(len(shapes)) + 0.2)]
        root = min((least_squares(residual, x) for x in starts), key=lambda fit: fit.cost).x
        fits.append(curves(np.tensordot(root**2, parts, 1)))
        show(f"fitted mixture, {name}", fits[-1])
        weights = zip(shapes, root**2 / (root**2).sum())
        print("   share of the surface:", ", ".join(f"{r:.2f}: {w:.0%}" for r, w in weights if w > 0.005))
    show("equal mixture, change without failed sizes", *mixtures[::-1])
    change = mixtures[1][0, 0] / mixtures[0][0, 0] - 1
    print(f"brightness at 5 degrees: {change:+.1%}, measured to {uncertainty[0, 0] / lab[0, 0]:.1%}")
    return lab, uncertainty, {r: curves(x) for r, x in everything.items()}, mixtures, fits


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("compute", "compare"):
        sys.exit(__doc__)
    if sys.argv[1] == "compute":
        for text in sys.argv[4:]:
            a, _, b = text.partition("/")
            compute(sys.argv[2], sys.argv[3], float(a) / float(b or 1))
    else:
        compare(*sys.argv[2:])
