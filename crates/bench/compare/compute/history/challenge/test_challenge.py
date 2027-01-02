"""Check split isolation, pairing, selection, and severe losses."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pilot as p
import review


class TestChallenge(unittest.TestCase):
    def test_empty_archive(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            review.audit(Path(tmp))

    def test_roles_and_clocks(self):
        self.assertEqual(tuple(p.roots()), p.PANELS)
        with patch.object(p, "draw", return_value=1 - 2**-53):
            self.assertEqual(p.switches("J", (0, 0, 0, 0)), (300,) * 5)
            self.assertEqual(p.switches("L", (0, 0, 0, 0)), (300,) * 5)
        with self.assertRaises(ValueError):
            next(p.jobs("screen", "example", {}))

    def test_returns_and_coincident_actions(self):
        for task, split in itertools.product(p.TASKS, ("seeds", "inside")):
            n = 30 if split == "seeds" else 24
            expected = p.oracle.score((1.0, 0.0, 0.0) * 54, p.oracle.table(task, split))
            self.assertAlmostEqual(p.value(task, "S", bytes(n)), expected.value)
        stream = p.seeds("test", "screen", "reserve", 0)
        d = p.replay("reserve", (bytes(30), bytes(30)), stream, (274,) * 5, 336)
        self.assertEqual(d, [0.0] * 56)

    @patch.object(p, "N", 4)
    def test_challenger_is_selected_only_by_development(self):
        values = {
            k: [0.0] * 21
            for k in itertools.product(p.TASKS, p.BUDGETS, p.MODES[:2], range(4))
        }
        for x in values.values():
            x[9] = 0.4
            x[10] = 0.35
        values["dispatch", 336, "J", 3][11] = 1.5
        selected, _ = p.tune(values)
        self.assertEqual(p.pair(selected, "dispatch", 336), (9, 11))
        self.assertEqual(p.pair(selected, "reserve", 336), (9, 10))
        values["dispatch", 336, "L", 1] = [0.0] * 21
        with self.assertRaises(ValueError):
            p.tune(values)

    @patch.object(p, "N", 4)
    def test_exchange_and_paired_losses(self):
        fixed = {}
        data = {}
        for task, t in itertools.product(p.TASKS, p.BUDGETS):
            for name, j in (("F", 9), ("B", 10), ("single", 3), ("P", 16)):
                fixed[task, t, name] = j
            for s, i in itertools.product(p.MODES, range(4)):
                q = [0.0] * 21
                q[10] = 0.01 if i == 2 else -0.025
                data[task, t, s, i] = (
                    q,
                    q,
                    ((0, 0.0, 0.0), (i in (1, 2), 0.0, 0.0)),
                    [0.0, 0.0, 0, 0],
                )
        values, _ = review.comparisons(data, fixed)
        self.assertEqual(
            values["reserve", 336, "S", "inside", "X"], [-0.025, 0.0, 0.0, -0.025]
        )
        self.assertIn("losses\t12\tFalse", review.gates(values)["decision.tsv"])


if __name__ == "__main__":
    unittest.main()
