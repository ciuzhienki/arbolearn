# usage: python3 -BS test_review.py
"""Synthetic, offline checks for the streaming experiment."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import audit
import intervals
import records
import review
import tables


class Stream(unittest.TestCase):
    def test_raw_bits_and_legal_order(self):
        self.assertEqual(
            audit.decode([0x3F800000, 0xC0000000, 0], [[1, 0], [3]]),
            [[1.0, -2.0], [0.0]],
        )
        for bad in ([0x7F800000], [0x7FC00000], [-1], [2**32], [False], []):
            with self.assertRaises(ValueError):
                audit.decode(bad, [[0]])

    def test_signed_changes_and_numerical_ties(self):
        # Exactly 19/66 ties the prior average. The implementation sums fractions in arrival order.
        make = lambda n: [[1, 0]] * n + [[0, 1]] * (66 - n)
        rows = [make(n) for n in (0, 23, 10, 31, 12, 12, 12, 12, 12)]
        traces, (_, extra, affected) = audit.schedules(rows)
        self.assertEqual((extra, affected), (1, 1))
        self.assertEqual(traces["stable"][4], [1, 1])
        self.assertEqual(records.coefficients(traces["stable"])[:4], [0] * 4)
        self.assertEqual(audit.reversal([[0, 0], [1]], [[0, 1], [0]]), (1, 1))

    def test_cold_start_and_uncertainty(self):
        points = [[[-1, 0], [0]], [[-1, 0], [1]], [[1, 0], [2]]] + [[[0, 0], [0]]] * 6
        traces, _ = audit.schedules(points)
        self.assertEqual(traces["confidence"][2], [1, 3])
        self.assertEqual(traces["surprise"][2], [0.2, 2.2])
        self.assertEqual(traces["neutral"][1], [0.5, 1])
        self.assertEqual(records.coefficients(traces["swa2"]), [0] * 7 + [0.5, 0.5])
        self.assertAlmostEqual(records.coefficients(traces["ema8"])[0], (7 / 8) ** 8)
        self.assertEqual(audit.evidence([[[0, 0]], [[0, 0]]], [[0, 0]]), (0, 0))
        with self.assertRaises(ValueError):
            records.coefficients([[0, 0]] * 9)

    def test_controls_are_strong_and_frozen(self):
        for end, n in [(768, 12), (1536, 18)]:
            dates = records.checkpoints(end)
            self.assertEqual(len(set(dates)), n)
            self.assertIn(64, dates)
            scores = dict.fromkeys([*map(str, dates), *records.FIXED], 0)
            self.assertEqual(records.choices(scores, end)["fixed"][0], str(end))
            scores.update({"64": 2, "uniform": 3, "swa3": 3})
            self.assertEqual(records.choices(scores, end)["fixed"], ["uniform", "swa3"])
            self.assertEqual(
                records.choices(scores, end)["checkpoint"], ["64", str(end)]
            )
            self.assertIn(512 * end // 1536, dates)

    def test_projections_and_serialized_costs(self):
        audit.projections(
            [{"projections": [0, 1]}, {"projections": [1, 3]}],
            {"projections": [0.25, 1.5]},
            [0.75, 0.25],
        )
        with self.assertRaises(ValueError):
            audit.projections([{"projections": [0, 1]}], {"projections": [1, 1]}, [1])
        self.assertEqual(audit.checkpoint_bytes("lake", "confidence"), 21512 + 1068)
        run = SimpleNamespace(parameters=2671, end=768, task="lake")
        self.assertEqual(
            tables.costs(run, "nine"), (768, 768 * 44, 0, 9, 9 * 2671 * 4, 8 * 2671 * 4)
        )
        self.assertEqual(tables.costs(run, "64")[:2], (64, 64 * 44))
        self.assertEqual(tables.costs(run, "stable")[2:4], (9, 1))

    def test_clustered_intervals_and_severe_gate(self):
        self.assertAlmostEqual(intervals.critical(4, 0.025), 3.1824463053, 9)
        self.assertAlmostEqual(intervals.critical(192), 3.3301755051, 9)
        self.assertAlmostEqual(
            intervals.upper_loss(0, 192), 1 - (0.05 / 48) ** (1 / 192)
        )
        self.assertLess(intervals.upper_loss(1, 192), 0.05)
        self.assertGreater(intervals.upper_loss(2, 192), 0.05)
        self.assertEqual(intervals.clusters([1, -1, 2, 4]), [0, 3])
        self.assertEqual(intervals.inference([1] * 384, 1, (1, 1))[-2:], (0, 0))
        rare = [-2, -2, -2, -2] + [1] * 380
        row = intervals.inference(rare, 1, (0.8, 1.0))
        self.assertEqual(row[-5:-3], (4, 2))
        self.assertEqual(row[-2:], (1, 0))
        result = intervals.bootstrap({"a": [1, 2], "b": [-1, -2]}, 200, 0.05)
        self.assertEqual(result, {"a": (1, 2), "b": (-2, -1)})

    def test_archive_is_required_even_for_one_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in review.FILES[:-1]:
                (folder / name).write_text("synthetic")
            with self.assertRaisesRegex(ValueError, "missing"):
                review.check(folder, False)


if __name__ == "__main__":
    unittest.main()
