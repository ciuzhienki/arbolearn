"""Small, offline controls for the independent policy and inference checks."""

import io
import itertools
import math
import struct
import tempfile
import unittest
from pathlib import Path

import audit
import oracle
import records as r
import review


class AuditTests(unittest.TestCase):
    def test_every_context_stays_stochastic(self):
        for task in r.TASKS:
            for i, a, shifted in itertools.product(range(66), range(3), (False, True)):
                p, _ = oracle.law(task, i, a, shifted)
                self.assertTrue(0.02124 < p < 0.93126)
            optimal = [row[4] for row in oracle.table(task, "seeds")]
            for a in range(3):
                self.assertTrue(any(row[a] < 1e-10 for row in optimal))

    def test_backward_policy_and_forward_occupancy_match(self):
        predictions = [float(i % 7) for i in range(66 * 3)]
        for task, split in itertools.product(r.TASKS, oracle.RANGES):
            rows = oracle.table(task, split)
            score = oracle.score(predictions, rows)
            first, last = oracle.RANGES[split]
            target = "service" if split == "transfer" else task
            probability = [1 / len(rows)] * len(rows)
            total = 0.0
            for state in range(first, last):
                j = state - first
                action = max(range(3), key=lambda k, s=state: predictions[3 * s + k])
                self.assertEqual(action, score.actions[j])
                p, reward = oracle.law(target, state, action, split == "shift")
                total += probability[j] * reward
                if state % 6 < 4:
                    next_row = j // 2 * 2 + 2
                    probability[next_row] += 0.95 * probability[j] * (1 - p)
                    probability[next_row + 1] += 0.95 * probability[j] * p
            self.assertAlmostEqual(total, score.value)
            optimal = [0.0] * len(predictions)
            for _, offset, _, _, costs, _, _ in rows:
                optimal[offset : offset + 3] = [-x for x in costs]
            best = oracle.score(optimal, rows)
            self.assertEqual(best.optimal, 1.0)
            self.assertEqual(best.regret, 0.0)
            self.assertEqual(best.agreement, 1.0)
            self.assertAlmostEqual(best.error, 0.0)
            self.assertGreaterEqual(best.value + 1e-10, score.value)

    def test_weighting_ignores_held_out_states_and_tracks_resets(self):
        first = [1.0, 0.0, -1.0] * 30
        reversal = [0.0, 1.0, -1.0] * 30
        q = [first] * 2 + [reversal] * 7
        weights, windows, jumps = audit.coefficients(q)
        self.assertEqual(windows, [1, 2, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(jumps, 30)
        self.assertEqual(weights["confidence"][2], 1.0)
        self.assertAlmostEqual(weights["surprise"][2], 0.2)
        self.assertEqual(weights["stable"], [0.0, 0.0] + [1.0] * 7)
        self.assertEqual(
            audit.coefficients([row + [math.nan] * 108 for row in q]),
            (weights, windows, jumps),
        )
        for name in r.AVERAGES:
            self.assertGreater(sum(weights[name]), 0.0)
            self.assertEqual(len(weights[name]), 9)

    def test_selection_uses_a_joint_rank_grid_including_zero(self):
        def value(x):
            return [oracle.Score(x, 0.0, 0.0, 0.0, 0.0, 0.0, b"")]

        dev = {
            (task, budget, "seeds", loss, name): value(0.0)
            for task, budget, loss, name in itertools.product(
                r.TASKS[:2], r.BUDGETS, r.RANKS, review.ORDER
            )
        }
        dev["reserve", 336, "seeds", "huber", "ema25"] = value(2.0)
        dev["dispatch", 336, "seeds", "rank50", "swa2"] = value(3.0)
        result = review.select(dev)
        self.assertEqual(result["dispatch", 336], ("final", "final", "rank50", "swa2"))
        self.assertEqual(result["reserve", 336], ("final", "ema25", "huber", "ema25"))
        self.assertEqual(result["service", 336], ("final", "ema25", "rank50", "swa2"))
        self.assertEqual(result["service", 672], ("final", "final", "huber", "final"))

    def test_paired_limits_and_tail_gate(self):
        self.assertEqual(review.intervals([1.0] * 128, 0, 100), (1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(review.upper_bound(0, 128), 1 - (0.05 / 24) ** (1 / 128))
        self.assertGreater(review.upper_bound(1, 128), 0.05)
        self.assertEqual(review.signs([-0.1, 1e-11, 0.2]), (1, 1, 1, -0.1))

    def test_missing_and_malformed_records_are_errors(self):
        with (
            tempfile.TemporaryDirectory() as path,
            self.assertRaisesRegex(ValueError, "missing history records"),
        ):
            review.report(Path(path))
        job = r.Job("reserve", 0, 1, 2, 30)
        for data in (b"", struct.pack("<4d", 0.0, math.inf, 0.0, 0.0)):
            with self.assertRaises(ValueError):
                r.read_fit(io.BytesIO(data), job, "huber", 336)


if __name__ == "__main__":
    unittest.main()
