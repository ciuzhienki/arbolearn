"""Offline tests for the site study. No archive, compiler, or third party modules."""

import gzip
import math
import tempfile
import unittest
from pathlib import Path

import audit_sites as audit
import site_data as sd
import site_effects as se
import verify_sites as verify


class TestDesign(unittest.TestCase):
    def test_commitment_and_distinct_streams(self):
        roots = sd.roots()
        self.assertEqual(tuple(roots), tuple(sd.PANELS))
        self.assertTrue(set(verify.SITES).isdisjoint(verify.TARGETS))
        self.assertEqual(sd.draw(0, 0), 0.8833108082136426)

    def test_sweep_accounting(self):
        order = list(range(21))
        picks = bytes([20] * 7)
        for b in sd.BUDGETS:
            for d in range(25):
                schedule = picks if 4 <= d < 24 else bytes([255] * 7)
                counts = sd.reconstruct(order, 0.5, d, b, schedule)
                self.assertEqual(sum(counts), b)
                self.assertLessEqual(max(counts), 160)
                if 8 <= d < 24:
                    batch = b // 28 * (2 - (d - 8) // 4 % 2)
                    self.assertEqual(audit.donor_labels(b, d), (b - batch) * 18)
        with self.assertRaises(ValueError):
            sd.reconstruct(order, 0.5, 8, 140, bytes([21] * 7))

    def test_selection_splits_smoothing_from_sites(self):
        means = dict.fromkeys(sd.FULL, 0.0)
        means.update(
            {
                (5, 2): 0.4,
                (8, 2): 0.31,
                (8, 3): 0.34,
                (9, 2): 0.310000000001,
                (10, 0): 0.41,
                (24, 5): 0.60,
            }
        )
        fixed = sd.choose(means)
        self.assertEqual(fixed, sd.Choice(5, 2, 8, 3, 10, 0, 5))
        methods = dict(zip(sd.METHODS, fixed.methods(), strict=True))
        self.assertEqual(methods["B"], (5, 2))
        for method in "ADX":
            self.assertEqual(methods[method], (8, 2))
        self.assertEqual(methods["R"], (8, 3))
        self.assertEqual(methods["T"], (10, 0))

    def test_inverse_and_rewards(self):
        inverse = verify.inverse([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(inverse[0][1], -1 / 3)
        value, actions, _ = verify.solve([(1.0, 0.5)] * 18)
        self.assertAlmostEqual(value, 1 + 2 * 0.95 / 3 + 0.95**2 / 3)
        self.assertEqual(actions, bytes(6))
        for family in sd.FAMILIES:
            for i in range(12):
                for x in (0.0, sd.draw(i, 4), 1.0):
                    self.assertTrue(
                        all(0 < p < 1 for p, _, _ in verify.table(family, i, x))
                    )

    def test_missing_or_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                audit.inventory(p)
            for name in (*sd.FILES, "extra"):
                (p / name).touch()
            with self.assertRaises(ValueError):
                audit.inventory(p)

    def test_nonfinite_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            panel = "development"
            job = next(sd.jobs(panel, "debug", 1))
            with gzip.open(p / "development.bin.gz", "wb") as f:
                f.write(sd.HEAD.pack(b"SIT1", *job.seeds, 1.0))
                f.write(
                    sd.ROW.pack(0, 0, bytes(21), bytes(7), bytes(252), math.nan, 0, 0.0)
                )
            with self.assertRaises(ValueError):
                next(sd.read(p, panel, "debug", n=1))


class TestInference(unittest.TestCase):
    def test_exact_limits(self):
        for k in (0, 3, 11, 19):
            p = se.upper(k, 20)
            exact = sum(
                math.comb(20, j) * p**j * (1 - p) ** (20 - j) for j in range(k + 1)
            )
            self.assertAlmostEqual(exact, se.ALPHA, places=13)
        self.assertEqual(se.upper(20, 20), 1.0)
        with self.assertRaises(ValueError):
            se.upper(21, 20)

    def test_two_gate_boundaries(self):
        for threshold, last, first in ((0.01, 53, 114), (0.05, 345, 477)):
            for k in (last, last + 1, first - 1, first):
                row = se.risk(k, 8192, threshold)
                self.assertEqual(row[-2], k <= last)
                self.assertEqual(row[-1], k >= first)

    def test_parity_and_unresolved_risk(self):
        def decision(lo, hi, forward=True, reverse=True):
            return se.decision(lo, hi, [0.001, 0.0009], forward, reverse)

        self.assertEqual(decision(None, None), "unresolved")
        self.assertEqual(decision(-0.00049, 0.00049), "equivalent")
        self.assertEqual(decision(-0.0005, 0.00049), "unresolved")
        self.assertEqual(decision(-0.0001, 0.0001, True, False), "unresolved")
        self.assertEqual(decision(0.00051, 0.00098), "gain")
        self.assertEqual(decision(0.00051, 0.00098, False), "unresolved")
        self.assertEqual(
            se.decision(0.00051, 0.00098, [0.0, 0.001], True, True), "unresolved"
        )
        self.assertEqual(
            se.decision(-0.002, -0.001, [-0.002, -0.001], False, True), "loss"
        )

    def test_local_harm_can_point_both_ways(self):
        pool = se.Pool()
        for panel in sd.BLIND:
            for i in range(sd.PANELS[panel]):
                pool.laws.append((panel, i, "wide"))
                pool.data["A"].append(0.0)
                pool.data["B"].append(0.0)
                for kind in ("loss", "gain"):
                    pool.data["AB", kind].append(0.1 if i < 250 else 0.0)
                pool.data["AB", "location"].append(0.0)
                pool.data["AB", "other"].append(1.0)
        row, risks, cases = se.contrast(pool, ("ramp", 140), "AB")
        self.assertEqual([r[5] for r in risks], [0, 500, 0, 500])
        self.assertEqual([r[-1] for r in risks], [0, 1, 0, 1])
        self.assertEqual(row[-1], "unresolved")
        self.assertEqual([r[-2] for r in cases], [0, 1])


if __name__ == "__main__":
    unittest.main()
