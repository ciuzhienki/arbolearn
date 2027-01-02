"""Regression tests for eligibility, paired accounting, risk, and selection."""

import itertools
import math
import random
import unittest
from collections import Counter
from fractions import Fraction

from actions import CAPS, Pick, allocate, decide, sufficient
from frames import End, Run, Sample, games, prefix, status, total
from review import PANELS, choose, classify, limits, measure


def sample(n, index, flag=0):
    return Sample(
        n, 50 * n, 5 * n, tuple(n if j == index else 0 for j in range(9)), flag
    )


def mock(i=0):
    b = End(32, 33, 2, 0, 2000, 87)
    c = End(48, 45, 5, 0, 3000, 120)
    checks = (sample(16, 2), sample(32, 4), sample(64, 6))
    # Different audit totals make leakage of later observations observable.
    audit = ((sample(1024, 6), sample(4096, 2, -1)), (sample(1024, 6, 1),))
    return Run(b, c, i, checks, audit)


class Checks(unittest.TestCase):
    def test_mixture_matches_exact_fractions(self):
        rng = random.Random(7)
        yes = no = 0
        for n in (16, 32, 64, 128, 256):
            for _ in range(80):
                vals = tuple(rng.choices(range(9), k=n))
                h = tuple(vals.count(i) for i in range(9))
                exact = sum(
                    math.prod(
                        (1 + Fraction(k, 8) * Fraction(4 * (i % 3 - i // 3) + 1, 8))
                        ** x
                        for i, x in enumerate(h)
                    )
                    for k in (1, 2, 4, 8)
                )
                ok = exact >= 640 and total(h) > 0
                self.assertEqual(sufficient(Sample(n, n, n, h, 0)), ok)
                yes += ok
                no += not ok
        self.assertTrue(yes and no)

    def test_stopping_uses_only_paid_pairs(self):
        r = mock()
        self.assertEqual(decide(r, False, "latest", 64), Pick())
        self.assertEqual(decide(r, True, "latest", 64), Pick(True))
        self.assertEqual(decide(r, True, "sequential", 64), Pick(True, 16, 800, 80))
        self.assertEqual(decide(r, True, "fixed", 64), Pick(False, 64, 3200, 320))
        self.assertEqual(decide(r, True, "mean", 64), Pick(False, 64, 3200, 320))

    def test_slot_completion_and_ties(self):
        r = mock()
        stop = r.base._replace(solved=1)
        done = Run(stop, stop, 0, (), ())
        pool = [done] * 4 + [r] * 4
        for name in ("full", "slots", "gap"):
            self.assertEqual(allocate(pool, name), set(range(4, 8)))
        pool = [mock(i) for i in range(7, -1, -1)]
        self.assertEqual(allocate(pool, "slots"), set(range(4)))
        self.assertEqual(allocate(pool, "gap"), set(range(4, 8)))
        self.assertEqual(allocate([r] * 8, "gap"), set(range(4)))
        self.assertEqual(allocate([done] * 8, "full"), set())

    def test_work_and_independent_scores(self):
        r = mock()
        runs = [r] * 8
        picks = [Pick(True, 16, 800, 80)] * 2 + [Pick()] * 6
        cost = Counter()
        measure(runs, set(range(4)), picks, cost)
        self.assertEqual(
            [cost[k] for k in ("rows", "extra_rows", "pairs", "steps")],
            [312, 48, 32, 1600],
        )
        row = Counter()
        self.assertEqual(classify(runs, picks, 0, row, None), -0.5)
        self.assertEqual(row["possible_pools"], 0)
        self.assertEqual(row["win_loss"], 2048)
        self.assertEqual(classify(runs, picks, 1, row, None), -0.5)
        self.assertEqual(row["certain_pools"], 1)
        self.assertEqual(row["certain"], 2)

    def test_bounds_and_empty_denominators(self):
        for n in (1024, 4096, 16384, 65536):
            for score in (-n // 4, -n // 4 - 1, n, -n):
                x = score / n + 0.25
                self.assertEqual(
                    status(score, n),
                    int(x < -math.sqrt(176 / n)) - int(x > math.sqrt(176 / n)),
                )
        for n in (0, 147, 148):
            row = Counter(pools=4096, changed_pools=n)
            self.assertEqual(limits(row)[-1], int(n >= 148))

    def test_terminal_counts_require_separate_batches(self):
        def record(n, excess=0):
            return f"V 1 {n} {50 * n} 100 0 0 0 0 {n + excess} 0 0 0 0"

        with self.assertRaises(ValueError):
            games(iter([record(1024, 1)]), 1, Counter())
        with self.assertRaises(ValueError):
            games(iter([record(1024), record(4096)]), 1, Counter())
        first = "P 32 32 32 32 1 0 300 45 0:0:-2000000 1:32:42011"
        self.assertEqual(prefix(first, 32, 32, {0, 1})[1], 0)
        with self.assertRaises(ValueError):
            prefix(first.replace("1:32", "1:31"), 32, 32, {0, 1})
        with self.assertRaises(ValueError):
            prefix(first.replace("0:0:-2000000", "0:0:28"), 32, 32, {0, 1})

    def test_smallest_cap_near_best_finalist(self):
        table = {}
        for p, b, cap in itertools.product(("dev", "validation"), (32, 64), CAPS):
            gains = {"dev": (0, 6, 7), "validation": (10, 3, 4 if b == 32 else 7)}
            table[p, b, cap] = {"gain": gains[p][CAPS.index(cap)]}
        self.assertEqual(PANELS["validation"], 256)
        self.assertEqual(choose(table)[0], {32: 128, 64: 256})


if __name__ == "__main__":
    unittest.main()
