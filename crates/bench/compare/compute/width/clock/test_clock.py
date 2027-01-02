"""Offline checks for action, budget, safety, and latency comparisons."""

import itertools
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import decision
from clock import review


class Controls(unittest.TestCase):
    def test_analytic_actions(self):
        root = SimpleNamespace(
            q=[6.75, 5.625] + [1.125] * 30, r=[6.75, 6.75] + [1.125] * 30, mean=(0, 1)
        )
        rates = (8, 16)
        branches = decision.branches(root, 6.75, [*rates, *([0] * 30)])
        for n in (16, 32, 36, 38, 64):
            depth = n // 2
            noise = []
            estimates = []
            for q, hits in zip(root.q[:2], rates, strict=True):
                reward = hits / 16
                noise.append(q - 6.75)
                estimates.append([q])
                for _ in range(depth - 1):
                    noise.append(reward + q - q / 0.9)
                    estimates[-1].append(0.9 * (reward + estimates[-1][-1]))
            sigma = (statistics.fmean(x * x for x in noise) / 2) ** 0.5
            scores = [
                branches[i][1] + math.sqrt(depth) * statistics.fmean(row) / sigma
                for i, row in enumerate(estimates)
            ]
            self.assertEqual(decision.choice(branches, n), int(scores[1] > scores[0]))

    def test_all_predecessors(self):
        pairs = [pair for row in decision.ORDERS for pair in itertools.pairwise(row)]
        self.assertEqual(len(set(pairs)), 12)
        for column in zip(*decision.ORDERS, strict=True):
            self.assertEqual(set(column), set(decision.METHODS))

    def test_bartlett_via_overlapping_windows(self):
        series = [1, 5, 8, 7, 9, 3, 2] * 6
        centered = [x - statistics.fmean(series) for x in series]
        for lag in (0, 4, 16):
            padded = [0] * lag + centered + [0] * lag
            energy = sum(
                sum(padded[i : i + lag + 1]) ** 2 for i in range(len(padded) - lag)
            )
            expected = energy / (lag + 1) * len(series) / (len(series) - 1)
            self.assertAlmostEqual(review.variance(series, lag), expected)
        self.assertEqual(review.bound(1, 0), (-math.inf, 1.0))

    def test_binomial_boundary(self):
        self.assertLess(review.prior.upper(752, 16384, review.ALPHA), 0.05)
        self.assertGreater(review.prior.upper(753, 16384, review.ALPHA), 0.05)

    def test_budget_and_direction(self):
        def data(i):
            return {
                k: ((0,) * 8, (0 if k else 0.5,) * 8, (k or 37) + i % 3)
                for k in decision.METHODS
            }

        pools = [("pilot", i, 1, data(i)) for i in range(32)]
        for fixed in (36, 38):
            pair, test = review.compare("pilot", pools, fixed)
            self.assertEqual(pair[3], -0.5)
            self.assertEqual(pair[8], 0)
            self.assertEqual(test[8], 1.0)
            self.assertEqual(test[-1], 0)

        with self.assertRaisesRegex(ValueError, "partial timing"):
            review.compare("pilot", pools[:-1], 36)

    def test_joint_decision_and_lag_sensitivity(self):
        def trial(fail_panel=0, fail_time=0, long=1):
            rows = [
                [
                    "panel",
                    "fixed",
                    "quality_direction",
                    "time_direction",
                    "gain_pass",
                    "risk_pass",
                    "time_pass",
                    "lag16_us",
                ]
            ]
            for p in (*review.PANELS, "both"):
                for k in (36, 38):
                    rows.append(
                        [
                            p,
                            k,
                            1 - int(p == "blind-a" and fail_panel),
                            1,
                            1,
                            1,
                            1 - fail_time,
                            long,
                        ]
                    )
            return review.verdict(review.prior.render(" ".join(rows[0]), rows[1:]))

        self.assertEqual(trial(), (True, False))
        self.assertEqual(trial(fail_panel=1), (False, False))
        self.assertEqual(trial(fail_time=1), (False, True))
        self.assertEqual(trial(long=-1), (True, True))

    def test_replay_ignores_clocks_but_keeps_fitting_work(self):
        text = "panel\tmean_us\tshared_draws\tfit_us\tmedian_us\nboth\t1\t4096\t3\t4\n"

        def stable(table):
            return review.stable("costs.tsv", table)

        self.assertEqual(
            stable(text), stable(text.replace("1\t4096\t3\t4", "7\t4096\t8\t9"))
        )
        self.assertNotEqual(stable(text), stable(text.replace("4096", "1")))
        with self.assertRaises(ValueError):
            stable(text.replace("4096\t", ""))

    def test_missing(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "missing clock records"),
        ):
            review.analyze(Path(directory) / "missing", [], False, None)


if __name__ == "__main__":
    unittest.main()
