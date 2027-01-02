# usage: python3 -BS test_ledger.py
"""Check shared collection accounting and the meanings of numerical thresholds."""

import math
import random
import unittest
from types import SimpleNamespace

import ledger
from ledger import review

c = review.contrasts


class Semantics(unittest.TestCase):
    def test_empirical_alpha_is_the_probability_in_each_tail(self):
        vector = (0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0)
        rng = random.Random(c.intervals.SEED)
        draws = 3000
        sample = sorted(
            sum(rng.choices(vector, k=len(vector))) / len(vector) for _ in range(draws)
        )
        limits = c.intervals.bootstrap({"readout": vector}, draws, alpha=c.TAIL)
        self.assertEqual(limits["readout"], (sample[2], sample[-3]))
        self.assertEqual(math.floor(c.TAIL * c.intervals.BOOTSTRAP), 166)

    def test_one_probe_shape_for_all_reads(self):
        for task in c.TASKS:
            _, live, truth = c.audit.oracle(task)
            menus = [truth[s] for s in live]
            pairs = sum(math.comb(len(row), 2) for row in menus)
            self.assertEqual(c.audit.reversal(menus, menus), (0, pairs))
            p = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
            self.assertEqual(
                c.audit.checkpoint_bytes(task, "stable"),
                4 + 8 * 8 + 8 * (len(live) + p) + pairs,
            )

    def test_isolated_budget_and_exchange_dependencies(self):
        run = SimpleNamespace(task="cliff", end=1536, parameters=6735)
        fixed = c.cost(run, "512")
        guarded = c.cost(run, "guard")
        peer = c.cost(run, "exchange")
        self.assertEqual(fixed[2], 512 * 148)
        self.assertEqual(fixed[8], 4 * 6735)
        self.assertEqual(guarded[3:7], (9, 0, 0, 16 * 6735))
        self.assertEqual(peer[3:7], (0, 1536 * 148, 9, 16 * 6735))
        self.assertEqual(guarded[-1], 4 * 6735)
        self.assertEqual(
            ledger.work(2)[2:], (6, 9216, 2 * 1536 * 247, 108, 180, 288, 372, 228)
        )

    def test_panel_boundary_and_single_tail_limit(self):
        self.assertEqual(c.PANELS["a"], c.PANELS["b"])
        self.assertEqual(c.CLUSTERS, 512)
        self.assertAlmostEqual(c.upper(11), 0.04763818726546)
        self.assertAlmostEqual(c.upper(12), 0.05034493324291)
        self.assertEqual(c.LIMIT, {"cliff": 1, "inventory": 1, "lake": 0.05})


if __name__ == "__main__":
    unittest.main()
