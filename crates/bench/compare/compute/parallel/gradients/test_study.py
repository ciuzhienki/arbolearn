"""Small offline checks for selection, scoring, and packet transport."""

import math
import subprocess
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

from collect import HERE
from records import Menu
from report import ORDER, contrasts, directed, tune
from simulate import BLOCKS, GAINS, METHODS, STEPS, K, controls, price, simulate


class StatisticsTests(unittest.TestCase):
    def test_validation_only(self):
        metrics = {m: dict.fromkeys(GAINS, 0.0) for m in ORDER}
        metrics["signed"]["gain1"] = 0.125
        metrics["signed"]["gain2"] = 0.125
        rows = [{"id": ["validation", 0, 0], "methods": metrics}]
        rates, _ = tune(rows)
        self.assertEqual(rates["signed"], 1)
        self.assertEqual(rates["ticket"], 0)
        rows[0]["id"][0] = "a0"
        with self.assertRaises(ValueError):
            tune(rows)

    def test_paired_packets(self):
        # Add a large shared error. A paired comparison has exactly zero variance.
        blocks = [[0.5, b, b + 1, 0, -2, 0, 1, -1] for b in range(BLOCKS)]
        stats = contrasts("b", [{"blocks": blocks}], {"signed": 4}, F(3, 4))
        self.assertEqual([v["mc_se"] for v in stats], [0.0, 0.0, 0.0])
        self.assertEqual([v["passed"] for v in stats], [1, 1, 0])
        self.assertEqual([v["estimate"] for v in stats], [0.25, 1.0, -1.0])

    def test_prefix_mixes_losses(self):
        prior = [1, 1]
        q = [-(10**9), 10**9]
        metrics = controls(prior, q, 0, [1, 3], F(3, 2))
        self.assertEqual(metrics["prefix"]["policy"], 0.0625)
        self.assertEqual(metrics["prefix"]["backup"], 1.125)
        self.assertEqual(metrics["prefix"]["worst_backup"], 2.25)
        for step, name in zip(STEPS, GAINS, strict=True):
            expected = step / 8 - math.log(math.cosh(step / 4))
            self.assertAlmostEqual(metrics["dense"][name], expected, places=14)
            self.assertAlmostEqual(metrics["prefix"][name], expected / 2, places=14)

    def test_budget_rounding(self):
        x = F(10, 3)
        self.assertLessEqual(F(directed(x)), x)
        self.assertGreaterEqual(F(directed(price(x), True)), x)
        self.assertLess(price(x) - x, F(1, 10**24))


class WorkerTests(unittest.TestCase):
    def test_sparse_views(self):
        cases = (
            ((1, 7, 11, 20, 8, 5), (-(10**9), 0, 1, 10**9, 313, -45)),
            ((4, 5, 5, 6), (777,) * 4),
            ((9, 1), (-(10**9), 10**9)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker"
            subprocess.run(
                [
                    "rustc",
                    "--edition",
                    "2024",
                    "-Dwarnings",
                    HERE / "worker.rs",
                    "-o",
                    worker,
                ],
                check=True,
            )
            for p, q in cases:
                menu = Menu("validation", 0, 0, (1, 2), p, 0, q, ((0,),) * K)
                info = simulate(menu, bytes(32), worker, blocks=2, width=3)
                self.assertLess(info["gap"], 1e-12)
                self.assertEqual(len(info["blocks"]), 2)
                self.assertTrue(all(m in info["methods"] for m in METHODS))
                if len(set(q)) == 1:
                    self.assertLess(info["methods"]["signed"]["policy"], 1e-27)
                    self.assertLess(info["methods"]["signed"]["backup"], 1e-27)


if __name__ == "__main__":
    unittest.main()
