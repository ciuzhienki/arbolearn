"""Check scoring, development controls, and screening logic on small synthetic cases."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path

import memory as m
import review


class TestMemory(unittest.TestCase):
    def test_coverage_and_roles(self):
        seeds = m.roots()
        self.assertEqual(tuple(seeds), m.PANELS)
        _, _, packet = next(m.jobs("development", seeds["development"]))
        self.assertEqual(m.HEAD.unpack(packet)[-1], 0)
        order = m.orders(m.HEAD.unpack(packet)[3])
        for i in range(6):
            self.assertEqual({a for row in order[i::6] for a in row[:2]}, {0, 1, 2})

    def test_score(self):
        rows = m.model("reserve", "jump")
        p, r = m.oracle.law("reserve", 0, 2)
        q = 0.6 * p + 0.2
        self.assertAlmostEqual(rows[0][1][2][0], r + (q - p) * 0.25)
        self.assertAlmostEqual(rows[0][1][2][2], 0.95 * q)
        self.assertEqual(rows[4][1][2][1:], (0, 0))
        for task in m.TASKS:
            table = m.oracle.table(task, "seeds")
            result = m.oracle.score([1, 0, 0] * 30, table)
            self.assertAlmostEqual(
                result.value, m.value(bytes(30), m.model(task, "stable"))
            )
        with self.assertRaises(ValueError):
            m.value(bytes([3] * 30), rows)

    def test_selection(self):
        values = {
            (*k, s, i, a): [0.0] * m.N
            for k, s, i, a in itertools.product(m.KEYS, m.MODES, range(10), range(8))
        }
        k = m.KEYS[0]
        for i in [6, 7]:
            values[*k, "stable", i, 3] = [1 + i * 1e-11] * m.N
        values[*k, "jump", 2, 5] = [0.99] * m.N
        selected, _ = review.tune(values)
        self.assertEqual(selected[*k, "both", "F"], (6, 3))
        self.assertEqual(selected[*k, "both", "C"], (7, 3))
        self.assertEqual(selected[*k, "jump", "K"], (2, 5))
        self.assertEqual(selected[*k, "both", "A"], (9, 0))
        values[*k, "stable", 6, 3].pop()
        with self.assertRaises(ValueError):
            review.tune(values)

    def test_dependent_cells_and_gate(self):
        changes = {
            (*k, s, arm): [0.0, 0.002]
            for k, s, arm in itertools.product(m.KEYS, m.MODES, ("F", "M", "K", "C"))
        }
        delta, se = review.aggregate(changes, m.KEYS, m.MODES, "F")
        self.assertAlmostEqual(delta, 0.001)
        self.assertAlmostEqual(se, 0.001 / math.sqrt(2))
        self.assertIn("advance", review.screen(changes)["decision.tsv"])
        for k in m.KEYS:
            changes[*k, "stable", "C"] = [-0.001] * 2
        self.assertIn("stop", review.screen(changes)["decision.tsv"])

    def test_archive_absence(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            review.review(Path(tmp))


if __name__ == "__main__":
    unittest.main()
