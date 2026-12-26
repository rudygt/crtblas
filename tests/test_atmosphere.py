"""Offline checks for the published scattering grid. Only Python and SQLite are needed."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from examples.atmosphere import database


class AtmosphereTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        database.load(self.db)

    def test_grid(self):
        self.assertEqual(self.db.execute("SELECT count(*) FROM particle").fetchone(), (54,))
        self.assertEqual(self.db.execute("SELECT count(*) FROM result").fetchone(), (216,))
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])
        for (total,) in self.db.execute("SELECT sum(number_fraction) FROM particle GROUP BY wavelength_nm, axis_ratio"):
            self.assertAlmostEqual(total, 1)

    def test_reference_agreement(self):
        rows = self.db.execute("""
            SELECT method, count(extinction_nm2), max(extinction_rel_error), max(scattering_rel_error)
            FROM comparison GROUP BY method
        """).fetchall()
        self.assertEqual({name: n for name, n, _, _ in rows}, {"fp64": 50, "mixed": 54, "tight": 54})
        for method, _, ext, sca in rows:
            self.assertLess(max(ext, sca), 2e-8 if method == "tight" else 3e-5)

    def test_omission(self):
        # Exclude only the three failed radii at 355 nm. A returned result
        # above the target at 532 nm is kept, so only 1300 nm is missing there.
        rows = self.db.execute("""
            SELECT wavelength_nm, failed, missing_fraction, missing_extinction_fraction,
                   retained_mean_nm2 / full_mean_nm2
            FROM omission WHERE failed > 0 ORDER BY wavelength_nm
        """).fetchall()
        self.assertEqual(len(rows), 2)
        for row, expected in zip(rows, [(355, 3, 0.25, 0.677400, 0.430134), (532, 1, 0.03, 0.150510, 0.875763)]):
            for value, target in zip(row, expected):
                self.assertAlmostEqual(value, target, places=6)
        self.assertEqual(
            self.db.execute("""
            SELECT count(*) FROM comparison WHERE status = 'failed' AND extinction_rel_error IS NULL
        """).fetchone(),
            (4,),
        )

    def test_bad_rows(self):
        row = ["355", "100", "3", "ok", "12", "60", "1e-5", "100", "95"]
        for index, value in [(3, "failed"), (3, "above_target"), (6, "nan"), (7, "inf"), (8, "110")]:
            bad = row.copy()
            bad[index] = value
            with self.assertRaises(ValueError):
                database.parse(bad, "mixed")

    def test_incomplete_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fp64.tsv"
            path.write_text("\t".join(database.FIELDS) + "\n")
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            with self.assertRaisesRegex(ValueError, "expected 54 rows"):
                database.load(db, Path(tmp))


if __name__ == "__main__":
    unittest.main()
