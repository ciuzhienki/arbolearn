"""Archive-free regressions for the score tables, certificates, and paired tests."""

import math
import unittest
from fractions import Fraction
from types import SimpleNamespace

from analysis import comparison, signs
from frozen import LIVE, NAMES, RATES, READOUT, TASKS, H, L
from ledger import clocks, method, tune
from review import compare
from witnesses import bound, witness


class Checks(unittest.TestCase):
    def test_strict_median_and_mean_differ(self):
        blocks = [
            SimpleNamespace(clocks={"Record": a, "Original": 100})
            for a in [80] * 19 + [115] * 4 + [1400]
        ]
        result = comparison(blocks, "Record", "Original", 1.15)
        self.assertEqual(result[3], 19)
        self.assertLess(signs(19), 0.05)
        self.assertGreater(signs(18), 0.05)
        self.assertGreater(result[9], 1.0)
        self.assertEqual(result[10:], (14.0, 23))

    def test_pilot_and_held_out_order(self):
        # Equal multipliers give the exact prior even with unpaid slots.
        p = (1, 1, 2)
        target = (0.25, 0.25, 0.5)
        job = SimpleNamespace(
            first=((0, 2), ((0, 1, 0, 1), (1,), (0,), (1, 0)), target, target)
        )
        self.assertEqual(witness(job, (p, (H, H, H))), (0.0, 0.0))
        job.first = (*job.first[:-1], (0.5, 0.25, 0.25))
        with self.assertRaises(ValueError):
            witness(job, (p, (H, H, H)))

    def test_compare_ignores_only_elapsed_time(self):
        def record(row):
            return [{"job": ["a", 1, "boards", []], "rows": [row]}]

        before = record("TIME 1 0 Teacher 400 2 9")
        compare(before, record("TIME 1 0 Teacher 180 2 9"))
        with self.assertRaises(ValueError):
            compare(before, record("TIME 1 0 Teacher 180 2 8"))
        with self.assertRaises(ValueError):
            compare(before, [])

    def test_keep_the_slowest_block_and_verify_work(self):
        job = SimpleNamespace(
            task="stations", calls=16, slots=4, roots=1, paid=32, original=29
        )
        rows = []
        for warm in (0, 1):
            for reverse in (0, 1):
                order = READOUT + LIVE
                for name in order[::-1] if reverse else order:
                    i, p = {
                        "Teacher": (16, 32),
                        "Record": (16, 32),
                        "Full": (16, 64),
                        "Original": (16, 29),
                        "Cache": (1, 4),
                    }.get(name, (0, 0))
                    ns = 3 if not warm else 180 if reverse else 10000
                    rows.append(["TIME", warm, reverse, name, ns, i, p])
        self.assertEqual(clocks(rows, job)["Teacher"], 10180)
        with self.assertRaises(ValueError):
            clocks(rows[:-1], job)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            clocks(rows, job)
        rows[0], rows[1] = rows[1], rows[0]
        rows[-1][-1] = 5
        with self.assertRaises(ValueError):
            clocks(rows, job)

    def test_bias_sign_and_nonfinite_values(self):
        # At sixteen repeats, a single MSE of one can vanish on averaging.
        cells = [
            "METHOD",
            "Budget",
            16,
            1,
            0,
            -1 / 15,
            1,
            0,
            0,
            0,
            0,
            1,
            "0000000000000000",
        ] + [0, 0, 0] * len(RATES)
        self.assertLess(method(cells, 16).bias2, 0)
        cells[5] = 0
        with self.assertRaises(ValueError):
            method(cells, 16)
        cells[5] = -1 / 15
        cells[-1] = math.nan
        with self.assertRaises(ValueError):
            method(cells, 16)

    def test_ties_go_to_lower_step(self):
        labels = {
            name: SimpleNamespace(gains=[(0, 0, 0)] + [(1, 0, 0)] * (len(RATES) - 1))
            for name in NAMES
        }
        validation = [
            SimpleNamespace(panel="validation", task=task, targets=labels)
            for task in TASKS
        ]
        self.assertEqual(tune(validation).count("\t0.0625\t"), 2 * len(NAMES))
        validation[0].panel = "b"
        with self.assertRaises(ValueError):
            tune(validation)

    def test_query_ceiling_is_conservative(self):
        menu = ((1,) * 256, (1 << 24,) * 256)
        charge, lower = bound([menu])
        exact = 256 * (1 - Fraction(255 * L, 255 * L + H) ** 4)
        self.assertLessEqual(exact, charge)
        self.assertLess(charge - exact, Fraction(256, 1 << 72))
        self.assertGreater(lower, 9_381_433_900_000)
        self.assertEqual(bound([((1,), (L,))]), (1, 0))


if __name__ == "__main__":
    unittest.main()
