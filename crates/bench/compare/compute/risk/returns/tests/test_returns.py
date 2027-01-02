"""Small exact chains for the retrospective accounting."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review import Score, cliff, dominates, panels, propagate


class Visits(unittest.TestCase):
    def test_falls_in_place_can_replace_clean_waits(self):
        def score(action):
            edges = list(cliff("0" * 36 + action, 0.7))
            return Score(*propagate(edges, 36, 37), action, 0)

        left, right = score("3"), score("1")
        self.assertAlmostEqual(left.stay, 0.85**64)
        self.assertAlmostEqual(left.stay, right.stay)
        self.assertAlmostEqual(left.visits, right.visits)
        self.assertAlmostEqual(left.idle, 0.85 * left.visits)
        self.assertAlmostEqual(right.idle, 0.15 * right.visits)
        self.assertGreater(right.fall, left.fall)
        self.assertLess(right.reward, left.reward)
        self.assertFalse(dominates(right, left))

    def test_trap_away_from_reset_leaves_both_measures_zero(self):
        edges = [(0, 1, 1.0, False), (1, 1, 1.0, False)]
        row = Score(*propagate(edges, 0, 2), "0", 1)
        self.assertEqual((row.stay, row.idle, row.goal), (0, 0, 0))
        self.assertEqual((row.visits, row.reward), (1, -64))

    def test_never_left_even_with_falls(self):
        edges = [(0, 0, 0.75, False), (0, 0, 0.25, True)]
        row = Score(*propagate(edges, 0, 1), "0", 0)
        self.assertEqual(
            (row.visits, row.stay, row.initial, row.after_fall, row.departed),
            (64.0, 1.0, 48.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(row.pure + row.mixed, row.initial)
        self.assertAlmostEqual(row.fall + row.repeat, 16.0)
        self.assertFalse(dominates(row._replace(trap=1), row))

    def test_equal_clean_and_failed_returns(self):
        edges = [
            (0, 0, 0.5, False),
            (0, 1, 0.5, False),
            (1, 0, 0.5, False),
            (1, 0, 0.5, True),
        ]
        row = Score(*propagate(edges, 0, 2), "0", 0)
        self.assertAlmostEqual(row.initial, 1.0)
        self.assertGreater(row.after_fall, 0)
        self.assertEqual(row.after_fall, row.after_move)
        self.assertAlmostEqual(row.idle, row.initial + row.after_move + row.after_fall)

    def test_goal_stops_the_clock(self):
        row = Score(*propagate([(0, 1, 1.0, False)], 0, 1), "0", 0)
        self.assertEqual((row.reward, row.goal, row.visits, row.idle), (-1, 1, 1, 0))

    def test_missing_records_fail(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            panels(Path(folder))


if __name__ == "__main__":
    unittest.main()
