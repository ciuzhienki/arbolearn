"""Ordinary checks need no archived observations or blind seeds."""

import math
import tempfile
import unittest
from collections import Counter
from itertools import pairwise
from pathlib import Path

from audit import Audit, deploy, optimal, shortest_batch
from diagram import EPSILON, LAYOUTS, UNIT, plan
from panels import Case, scenarios
from reports import TAIL, block_variance, clock_test, count_test
from review import archive_files


def synthetic():
    return Case("dev", "lake", "shared", 0, 403, 0, 0, "0")


class TestPlans(unittest.TestCase):
    def test_exact_static_lower_bounds(self):
        for layout, amount in zip(LAYOUTS, (42, 40), strict=True):
            p = plan(layout)
            self.assertEqual(len(p.order), amount)
            self.assertTrue(all(gap > EPSILON for _, _, gap in p.witness.values()))
            self.assertEqual(len(list(p.masks())), 2 * (amount - 1))
            self.assertEqual(len(set(p.codes)), p.counts[-1])

    def test_full_prices(self):
        for layout in LAYOUTS:
            p = plan(layout)
            for value in (0, 1, 9091, 10000):
                x = [0] * 256
                for k in p.gates:
                    x[k] = value
                self.assertEqual(
                    max(deploy(layout, x, walk) for walk in p.codes), optimal(layout, x)
                )

    def test_bad_stopping_and_work(self):
        c = synthetic()
        a = Audit(c)
        mask = (1 << 42) - 1
        scores, path, _ = a.solve(mask)
        seen = {0: 0}
        longest = 0
        for k in a.p.order:
            t = seen[k // 4] + 1
            seen.setdefault(a.p.moves[k], t)
            longest = max(longest, t)
        row = [
            "D",
            "0",
            path,
            scores[-1],
            scores[-1],
            24,
            longest,
            17,
            118,
            f"{mask:x}",
        ]
        self.assertEqual(a.verify(row, "0").regret, 0)
        for index, bad in (
            (2, 1),
            (3, -1),
            (4, 0),
            (5, 23),
            (6, 0),
            (7, 16),
            (8, 0),
            (9, "2"),
        ):
            with self.assertRaises(ValueError):
                a.verify([*row[:index], bad, *row[index + 1 :]], "0")

    def test_earlier_token_from_later_branch(self):
        reached = {0, 4}
        batch = [(0, 1), (1, 2), (4, 2), (2, 3)]
        self.assertEqual(shortest_batch(reached, batch), 2)
        self.assertEqual(reached, {0, 1, 2, 3, 4})
        with self.assertRaises(ValueError):
            shortest_batch({0}, [(1, 2), (2, 1)])

    def test_balance(self):
        rows = []
        for layout, law, i, _, order in scenarios("blind-a", "public-test"):
            if layout == "lake" and law == "independent":
                rows.append(order)
            if i == 8:
                break
        pairs = Counter((x, y) for row in rows for x, y in pairwise(row))
        self.assertEqual(len(pairs), 56)
        self.assertTrue(all(n == 1 for n in pairs.values()))

    def test_bounds_and_endpoints(self):
        self.assertEqual(count_test([-42, 4], 42)[1], -42)
        self.assertFalse(count_test([3] * 10, 42)[2])
        values = [2, 4] * 512
        brute = 42 * (TAIL ** (1 / 1024) * math.sqrt(44 * 46) / 42 - 1)
        self.assertAlmostEqual(count_test(values, 42)[1], brute)
        self.assertTrue(count_test(values, 42)[2])
        self.assertGreater(UNIT, EPSILON)

    def test_panel_weights(self):
        a = [i // 16 for i in range(512)]
        b = [2 * x for x in a]
        lo, ok = clock_test(a, b)
        self.assertTrue(ok)
        for bound, m in zip(lo, (4, 8), strict=True):
            x = [i - 15.5 for i in range(32)]
            sum_xy = sum(
                (1 - abs(i - j) / (m + 1)) * t * u
                for i, t in enumerate(x)
                for j, u in enumerate(x)
                if abs(i - j) <= m
            )
            self.assertAlmostEqual(block_variance(a, m), sum_xy / (32 * 31))
            self.assertAlmostEqual(
                bound, 23.25 - 3 * math.sqrt(5 * sum_xy / (4 * 32 * 31))
            )
        self.assertFalse(clock_test([4] * 512, a)[1])
        with self.assertRaises(ValueError):
            block_variance(a[:-1], 4)

    def test_missing_archive(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            archive_files(Path(d), ["dev"])


if __name__ == "__main__":
    unittest.main()
