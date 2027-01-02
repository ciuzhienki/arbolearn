"""Checks on ties, action masks, copy order, and paired diagnostics."""

import unittest

from review import check_clock, contrast, copies, decisions


class Decisions(unittest.TestCase):
    def test_ties_half_credit_and_optimal_set(self):
        result = decisions([([4.0, 4.0, 2.0], [2.0, 1.0, 2.0]), ([0.0], [1.0])])
        self.assertEqual(result["optimal"], 1.0)
        self.assertEqual(result["regret"], 0.0)
        self.assertEqual(result["concordance"], 0.25)
        self.assertEqual(result["gap_mae"], 0.0)
        self.assertEqual(result["gap"], 0.0)
        tied = decisions([([2.0, 1.0], [2.0, 2.0])])
        self.assertIsNone(tied["concordance"])
        self.assertEqual(tied["gap_mae"], 1.0)

    def test_action_gap_is_distinct_from_regret(self):
        result = decisions([([2.0, 4.0], [1.0, -1.0])])
        self.assertEqual(result["gap_mae"], 0.0)
        self.assertEqual(result["regret"], 2.0)
        self.assertEqual(result["concordance"], 0.0)
        self.assertEqual(result["optimal"], 0.0)
        with self.assertRaises(ValueError):
            decisions([([2.0], [1.0, 2.0])])

    def test_reverse_preserves_the_incomplete_tail(self):
        changes = [0, 1, 0, 2, 1, 0, 2, 3, 3, 0]
        times = copies("stable", 65, changes, 3, [])
        self.assertEqual(times, [14, 35, 63])
        self.assertEqual(copies("reverse", 65, changes, 3, times), [28, 49, 63])
        self.assertEqual(copies("14", 65, changes, 3, times), [14, 28, 42, 56])
        arm = {
            "unstable": changes,
            "copies": times,
            "mean": [1.0, 1.0],
            "tail": [1.0, 1.0],
            "first": [[1.0, 1.0]] * 7,
        }
        check_clock(arm, "huber", "stable", 65, 3, times)
        with self.assertRaisesRegex(ValueError, "copy schedule"):
            check_clock(
                {**arm, "copies": [14, 35, 56]}, "huber", "stable", 65, 3, times
            )
        with self.assertRaisesRegex(ValueError, "negative ranking"):
            check_clock({**arm, "tail": [1.0, 0.0]}, "ranking", "stable", 65, 3, times)

    def test_lower_loss_worse_policy_in_either_direction(self):
        good = {"late_huber": 1.0, "mean": 3.0}
        bad = {"late_huber": 0.5, "mean": 2.0}
        out = contrast([(good, bad), (bad, good), (good, good)])
        self.assertEqual(out[0], 0.0)
        self.assertEqual(out[2:], (1, 1, 1, 1, 0, 1, 1, 0, 1))


if __name__ == "__main__":
    unittest.main()
