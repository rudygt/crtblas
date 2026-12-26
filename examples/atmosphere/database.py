"""Check the four TSV files, summarize the experiment and optionally create a SQLite database."""

import argparse
import csv
import math
import sqlite3
from itertools import product
from pathlib import Path

from .generate import (
    AXIS_RATIOS,
    COUNTS,
    FIELDS,
    INDEX,
    REFERENCE_RTOL,
    SETTINGS,
    WAVELENGTHS_NM,
)

HERE = Path(__file__).parent

SCHEMA = """
CREATE TABLE settings (
    method TEXT PRIMARY KEY, tmatrix_tolerance REAL, ndgs INTEGER
);
CREATE TABLE particle (
    wavelength_nm INTEGER, radius_nm INTEGER, axis_ratio REAL,
    m_real REAL, m_imag REAL, number_fraction REAL,
    PRIMARY KEY (wavelength_nm, radius_nm, axis_ratio)
);
CREATE TABLE result (
    wavelength_nm INTEGER, radius_nm INTEGER, axis_ratio REAL,
    method TEXT REFERENCES settings, status TEXT, order_n INTEGER, points INTEGER,
    error_estimate REAL, extinction_nm2 REAL, scattering_nm2 REAL,
    PRIMARY KEY (wavelength_nm, radius_nm, axis_ratio, method),
    FOREIGN KEY (wavelength_nm, radius_nm, axis_ratio)
        REFERENCES particle (wavelength_nm, radius_nm, axis_ratio)
);
CREATE VIEW comparison AS
SELECT r.*,
       abs(r.extinction_nm2 / ref.extinction_nm2 - 1) AS extinction_rel_error,
       abs(r.scattering_nm2 / ref.scattering_nm2 - 1) AS scattering_rel_error
FROM result AS r JOIN result AS ref USING (wavelength_nm, radius_nm, axis_ratio)
WHERE ref.method = 'reference' AND r.method != 'reference';

-- Apply each solver's failure mask to the same reference values.
CREATE VIEW omission AS
WITH totals AS (
    SELECT r.method, wavelength_nm, axis_ratio,
           sum(r.status = 'failed') AS failed,
           sum(CASE WHEN r.status = 'failed' THEN number_fraction ELSE 0 END) AS missing_fraction,
           sum(CASE WHEN r.status != 'failed' THEN number_fraction ELSE 0 END) AS retained_fraction,
           sum(number_fraction * ref.extinction_nm2) AS full_mean_nm2,
           sum(CASE WHEN r.status != 'failed' THEN number_fraction * ref.extinction_nm2 ELSE 0 END)
               AS retained_nm2
    FROM particle JOIN result AS r USING (wavelength_nm, radius_nm, axis_ratio)
                  JOIN result AS ref USING (wavelength_nm, radius_nm, axis_ratio)
    WHERE ref.method = 'reference' AND r.method != 'reference'
    GROUP BY r.method, wavelength_nm, axis_ratio
)
SELECT *, retained_nm2 / retained_fraction AS retained_mean_nm2,
       1 - retained_nm2 / full_mean_nm2 AS missing_extinction_fraction
FROM totals;
"""


def parse(row, method):
    """Distinguish a missing cross section from a physical zero."""
    wavelength, radius, ratio, status, order, points, error, ext, sca = row
    key = int(wavelength), int(radius), float(ratio)
    estimate = float(error) if error else None
    if estimate is not None and not (0 <= estimate < math.inf):
        raise ValueError(f"{key} invalid error estimate")
    if status == "failed":
        if method == "reference" or (ext, sca) != ("NA", "NA"):
            raise ValueError(f"{key} invalid failure")
        ext = sca = None
    else:
        ext, sca = float(ext), float(sca)
        if not (0 < sca <= ext < math.inf):
            raise ValueError(f"{key} invalid cross sections for absorbing particles")
        expected = "ok"
        if method in SETTINGS:
            if estimate is None:
                raise ValueError(f"{key} missing error estimate")
            if estimate > SETTINGS[method][0]:
                expected = "above_target"
        if status != expected:
            raise ValueError(f"{key} inconsistent status")
    return (*key, method, status, int(order) if order else None, int(points) if points else None, estimate, ext, sca)


def load(db, directory=HERE):
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    settings = {**SETTINGS, "reference": (REFERENCE_RTOL, None)}
    db.executemany("INSERT INTO settings VALUES (?,?,?)", [(m, *s) for m, s in settings.items()])
    keys = list(product(WAVELENGTHS_NM, COUNTS, AXIS_RATIOS))
    db.executemany(
        "INSERT INTO particle VALUES (?,?,?,?,?,?)",
        [(w, r, a, INDEX.real, INDEX.imag, COUNTS[r] / sum(COUNTS.values())) for w, r, a in keys],
    )
    for method in settings:
        path = directory / f"{method}.tsv"
        with path.open(newline="") as stream:
            rows = csv.reader(stream, delimiter="\t")
            if next(rows, []) != list(FIELDS):
                raise ValueError(f"{path} unexpected columns")
            values = [parse(row, method) for row in rows]
        if len(values) != len(keys):
            raise ValueError(f"{path} expected {len(keys)} rows, got {len(values)}")
        db.executemany("INSERT INTO result VALUES (?,?,?,?,?,?,?,?,?,?)", values)
    db.commit()


def summary(db):
    print("Method     Status          Cases   Max relative differences from reference (ext, sca)")
    for method, status, n, ext, sca in db.execute("""
        SELECT method, status, count(*), max(extinction_rel_error), max(scattering_rel_error)
        FROM comparison GROUP BY method, status ORDER BY method, status
    """):
        errors = "-" if ext is None else f"{ext:.3g}  {sca:.3g}"
        print(f"{method:10} {status:15} {n:5}   {errors}")
    print("\nWhere dropping failed cases changes the mean extinction")
    print("Method      nm   Width/height    Missing number    Missing extinction    Change after renormalizing")
    for method, w, ratio, missing, lost, change in db.execute("""
        SELECT method, wavelength_nm, axis_ratio, missing_fraction, missing_extinction_fraction,
               retained_mean_nm2 / full_mean_nm2 - 1
        FROM omission WHERE failed > 0 ORDER BY method, wavelength_nm, axis_ratio
    """):
        delta = "undefined" if change is None else f"{change:+.2%}"
        print(f"{method:10} {w:4} {ratio:13g} {missing:17.2%} {lost:21.2%} {delta:>31}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Write to a new SQLite file. Existing databases are preserved.")
    parser.add_argument("--directory", type=Path, default=HERE, help="Directory holding the four TSV files.")
    args = parser.parse_args()
    connection = sqlite3.connect(":memory:")
    load(connection, args.directory)
    summary(connection)
    if args.output:
        connection.execute("VACUUM INTO ?", (args.output,))
