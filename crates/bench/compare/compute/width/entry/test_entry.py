"""Check the decision rules and the lower bound on regret without an archive."""

import unittest
from itertools import product
from unittest.mock import patch

import run


class TestEntry(unittest.TestCase):
    def test_paired_regret_uses_worlds(self):
        # The eight roots in each world share a difference. Treating them as independent would shrink the standard error.
        worlds = []
        for common, delta in ((-4, 1), (-8, 3)):
            for i in range(8):
                two = run.Pick(common - i, 0)
                gate = run.Pick(two.value - delta, 0)
                worlds.append(((0, 0), {"gate": gate, "w2": two}))
        self.assertEqual(run.paired_regret(worlds, "gate", "w2"), (2, 1))
        for incomplete in (worlds[:8], worlds[:-1]):
            with self.assertRaises(ValueError):
                run.paired_regret(incomplete, "gate", "w2")

    def test_missed_and_selection(self):
        for truth in product((-1, 0, 1), repeat=3):
            a = run.score(truth, 1, 0b011)
            b = run.score(truth, 2, 0b111)
            self.assertEqual(-a.value - a.miss, max(truth[:2]) - truth[1])
            self.assertGreaterEqual(a.miss, b.miss)
            best = max(a.value, b.value)
            self.assertEqual(-best, max(truth) - max(truth[1:]))
        with self.assertRaises(ValueError):
            run.score((2, 1), 1, 1)

    def test_incomplete(self):
        for size in (0, 1, 5):
            with self.assertRaisesRegex(ValueError, "multiple of four"):
                run.fit([None] * size, 0)
        with self.assertRaisesRegex(ValueError, "eight choices"):
            run.shift(range(7))
        with (
            patch.object(run.subprocess, "check_output", return_value=""),
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            run.rows("worker", "stock", "dev")

    def test_distinct(self):
        data = [
            ((i, 0), {"w2": run.Pick(-1, 0), "s3": run.Pick(-2 * (i % 2), 0)})
            for i in range(8)
        ]
        self.assertEqual(run.fit(data, 0), ([2, 4, 6], [False] * 4))

    def test_open_and_shift(self):
        # All values coincide. Empty bins stay closed, as does an observed zero net benefit.
        row = {"w2": run.Pick(-1, 1), "s3": run.Pick(-1, 0)}
        group = [((0, 1), row)] * 8
        self.assertEqual(run.fit(group, 0), ([0, 0, 0], [False] * 4))
        group[0] = ((0, 1), {**row, "s3": run.Pick(0, 0)})
        self.assertEqual(run.fit(group, 0)[1], [False, False, False, True])
        self.assertEqual(run.assign(group, 0, run.fit(group, 0)), [True] * 8)
        self.assertEqual(run.shift(range(16)), [*range(1, 8), 0, *range(9, 16), 8])


if __name__ == "__main__":
    unittest.main()
