"""Small checks of the independent reader. All inputs are generated in memory."""

import math
import unittest
from io import StringIO

import audit
import inference
import measure
import oracle
from plan import ADAPTIVE, DEFAULT, fixed


class ReferenceTests(unittest.TestCase):
    def test_known_seed_and_independent_stock_optimum(self):
        state, seed, values = next(oracle.roots("lake", 17))
        self.assertEqual((state, seed), (8, 4769764748656945089))
        self.assertAlmostEqual(values[1], 0.1178799928072283, places=10)
        self.assertEqual(len(oracle.grid("lake8")), 53)
        stock = oracle.inventory([1.0, 0.0, 0.0])
        self.assertEqual(stock[0].index(max(stock[0])), 4)
        self.assertAlmostEqual(max(stock[0]), 4 * 0.55 / 23 / 0.1, places=10)

    def test_disagreement_admits_the_action_that_caused_it(self):
        root = oracle.Root(0, (0, 0, 0, 1), (3, 2, 1, 0), (3, 0, 0, 3.5))
        self.assertEqual(root.plan("uncertain", 32), ("track", 0, 9, 2))
        row = audit.decision(
            "track,0,0,9,1,32,4,16,0,0,16", "uncertain", 32, root, True
        )
        self.assertTrue(root.optimal & row.tried)
        self.assertNotEqual(row.action, 3)
        for bad in ["track,0,0,3,1,32,4,16,16,0,0", "track,0,0,9,1,31,4,16,0,0,16"]:
            with self.assertRaises(ValueError):
                audit.decision(bad, "uncertain", 32, root, True)

    def test_a_near_tie_or_stale_runner_up_cannot_stop(self):
        old = (0, {0: 0.500001, 1: 0.5}, {0: 2, 1: 2})
        new = (0, old[1], {0: 4, 1: 4})
        self.assertFalse(audit.compare(old, new, 2, 1.0, 2)[1])
        new = (0, {0: 1.0, 1: 0.0}, {0: 4, 1: 2})
        old = (0, new[1], old[2])
        self.assertFalse(audit.compare(old, new, 2, 1.0, 2)[1])
        self.assertTrue(audit.compare(old, (0, new[1], {0: 4, 1: 4}), 2, 1.0, 2)[1])

    def test_visit_cap_and_priorities(self):
        rows = [
            audit.Decision(
                0, 3, 3, 48 if i >= 4 else 16, 16, 4, (True, False, float(i))
            )
            for i in range(8)
        ]
        audit.pooled("gain", 32, rows)
        rows[0].signal = (False, False, 0.0)
        with self.assertRaisesRegex(ValueError, "distribution"):
            audit.pooled("gain", 32, rows)
        rows[0].visits, rows[4].visits = 48, 16
        audit.pooled("gain", 32, rows)
        rows[4].visits += 1
        with self.assertRaisesRegex(ValueError, "total"):
            audit.pooled("gain", 32, rows)

    def test_grid_and_damaged_architecture_repeat(self):
        self.assertEqual(len(fixed("stock")), 240)
        self.assertEqual(len(set(fixed("lake"))), 96)
        self.assertIn(DEFAULT, fixed("cliff"))
        self.assertEqual(len(ADAPTIVE), 10)
        row = "D\t32\tstop\t5\tfirst\n"
        self.assertEqual(len(list(audit.pairs([row], [row.replace("5", "9")]))), 1)
        for altered in ["", row * 2, row.replace("first", "other")]:
            with self.assertRaises(ValueError):
                list(audit.pairs([row], StringIO(altered)))


class InferenceTests(unittest.TestCase):
    def test_student_integrals_against_closed_forms(self):
        for t in [0, 2, 4, 5, 12]:
            self.assertAlmostEqual(
                inference.probability(t, 1), 1 - 2 * math.atan(t) / math.pi
            )
            self.assertAlmostEqual(
                inference.probability(-t, 2), 1 - t / math.sqrt(2 + t * t)
            )
        self.assertAlmostEqual(inference.critical(191), 1.97246199)
        self.assertEqual(inference.paired([-0.05] * 192).p, 1)
        self.assertAlmostEqual(inference.upper(0, 192), 0.01548168)
        self.assertAlmostEqual(inference.upper(1, 2), math.sqrt(0.95))
        self.assertEqual(
            inference.holm({"a": 0.01, "b": 0.012, "c": 0.6}),
            {"a": 0.03, "b": 0.03, "c": 0.6},
        )

    def test_family_and_reporting_include_cost_and_harm(self):
        results = measure.Results()
        for task in ("lake", "cliff", "stock", "contracts", "lake8"):
            for budget in (32, 128):
                for arm, label, _ in measure.comparisons(DEFAULT):
                    sample = results.pairs[task, budget, arm, label]
                    n = 32 if task == "lake8" else 96
                    sample.by_panel = {"blind-a": [0.05] * n, "blind-b": [-0.04] * n}
                    sample.cost = [0] * (2 * n)
        report = results.contrasts().splitlines()
        self.assertEqual(len(report), 301)
        self.assertTrue(
            all(len(row.split("\t")) == len(report[0].split("\t")) for row in report)
        )


if __name__ == "__main__":
    unittest.main()
