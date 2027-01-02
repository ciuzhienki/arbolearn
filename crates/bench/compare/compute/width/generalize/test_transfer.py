"""Synthetic discounts, matched costs, selection rules, and safety cutoffs."""

import hashlib
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import panels
from generalize import review
from oracle import prior_order


def fixture():
    root = SimpleNamespace(
        q=[6.75, 5.625] + [0.0] * 30,
        r=[6.75, 6.75] + [0.0] * 30,
        mean=(0, 1),
        truth=(8.0, 6.0),
        best=8.0,
    )
    menu = panels.decision.branches(root, 6.75, [8, 16] + [0] * 30)
    return root, menu


class Transfer(unittest.TestCase):
    def test_closed_form_matches_stepwise_rollout(self):
        root, menu = fixture()
        for g in (0.65, 0.9, 0.99):
            for n in (16, 32, 64):
                scores = []
                errors = []
                for i, (_, log, q, rate, _, _) in enumerate(menu):
                    reward = 9 * (1 - g) / g * rate
                    sample = [q]
                    errors.append((q - max(root.q)) ** 2)
                    for _ in range(n // 2 - 1):
                        sample.append(g * (reward + sample[-1]))
                        errors.append((reward + q - q / g) ** 2)
                    scores.append(
                        (log, statistics.fmean(sample), (root.q[i] + root.r[i]) / 2)
                    )
                factor = math.sqrt(n // 2) / math.sqrt(statistics.fmean(errors) / 2)
                a, b = (x + factor * y for x, y, _ in scores)
                self.assertEqual(panels.choice(menu, root, n, g, None), int(b > a))
                for k in ("0", *panels.MIX):
                    w = int(k) / 4
                    a, b = (w * y + (1 - w) * z for _, y, z in scores)
                    self.assertEqual(
                        panels.choice(menu, root, n, g, k), int(b > a + 1e-8)
                    )
        self.assertEqual(
            [panels.choice(menu, root, 32, g, None) for g in (0.65, 0.99)], [1, 0]
        )

    def test_stored_prior_tie_near_rounding(self):
        root, _ = fixture()
        for delta in (0.0, 1.5e-8, 9 / 32):
            root.q = root.r = [8.0, 8.0 + delta] + [0.0] * 30
            root.mean = prior_order(root.q)
            menu = panels.decision.branches(root, max(root.q), [8] * 32)
            self.assertEqual(root.mean[0], int(delta > 1e-7))
            self.assertEqual(panels.choice(menu, root, 32, 0.65, "0"), int(delta > 0))

    def test_cost_action_and_extra_time(self):
        root, menu = fixture()
        data = [(None, root, 0, menu)] * 8

        def batch(label, extra, cell):
            return panels.arm(
                ["D", label, "100", "0", extra, *([cell] * 8)],
                label,
                (32,) * 8,
                data,
                0.65,
                hashlib.sha256(),
            )

        self.assertEqual(batch("native", "0", "1,32,1,32").moves, (1,) * 8)
        self.assertEqual(batch("2", "5", "1,32,1,32,0").rank, 5)
        self.assertEqual(batch("2", "0", "1,32,1,32,0").rank, 0)
        for args in (
            ("native", "0", "1,32,1,31"),
            ("native", "0", "0,32,1,32"),
            ("native", "5", "1,32,1,32"),
            ("2", "5", "1,32,1,32"),
            ("2", "5", "1,32,1,32,1"),
        ):
            with self.assertRaises(ValueError):
                batch(*args)

    def test_selection_only_uses_finalists(self):
        def rows(losses):
            arms = {
                str(i): SimpleNamespace(regret=[x] * 8) for i, x in enumerate(losses, 1)
            }
            return [(0, 0, 0, 0, 0, arms)]

        self.assertEqual(review.select(rows([1, 1, 2, 2]), rows([5, 4, 1, 3]))[0], "2")
        self.assertEqual(review.select(rows([1] * 4), rows([1] * 4))[0], "1")

    def test_bound_and_constants(self):
        self.assertLess(review.prior.upper(353, 8192, review.ALPHA), 0.05)
        self.assertGreater(review.prior.upper(354, 8192, review.ALPHA), 0.05)
        self.assertEqual(review.estimate([1.0] * 128, 0)[2], 1.0)

    def test_no_blind_jobs_without_a_frozen_choice(self):
        with self.assertRaisesRegex(ValueError, "choice"):
            list(review.tasks({}, "blind-a"))

    def test_fresh_checks_fixed_work(self):
        base = "rows\ttotal_us\tshared_draws\n264\t130\t4096\n"
        self.assertEqual(review.stable(base), review.stable(base.replace("130", "120")))
        self.assertNotEqual(
            review.stable(base), review.stable(base.replace("264", "263"))
        )

    def test_missing_panel_fails(self):
        with (
            tempfile.TemporaryDirectory() as path,
            self.assertRaisesRegex(ValueError, "missing panel"),
        ):
            list(panels.read(Path(path) / "missing", [], hashlib.sha256()))


if __name__ == "__main__":
    unittest.main()
