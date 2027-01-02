# usage: python3 -BS test_audit.py
"""Offline checks for the supplemental trust diagnostics."""

import unittest

from audit import balance, effort, labels
from reconstruct import Given, choose


class AuditTests(unittest.TestCase):
    def test_balanced_histories_before_loss_bounds(self):
        a = list(range(384))
        b = list(range(1000, 1384))
        balance(a + b)
        for invalid in (a + a, a + b[:-1], a + b[:-1] + [2000]):
            with self.assertRaises(ValueError):
                balance(invalid)

    def test_attempt_counts_are_distinct_from_deliveries(self):
        self.assertEqual(effort("0010" * 4, "1", 2), (4, 4))
        self.assertEqual(effort("1100" * 4, "1", 2), (4, 8))

    def test_bonus_matching(self):
        self.assertEqual(labels(12, {12: (0, 2, 0)}), ("evidence", "evidence_2"))
        self.assertEqual(labels(48, {48: (3, 4, 4)}), ("evidence_1", "evidence_1"))
        with self.assertRaises(ValueError):
            labels(48, {48: (3, 1, 4)})

    def test_failure_also_updates_the_local_estimates(self):
        # The next prediction falls from 0.35 to 41/195. The next best plan starts at 0.275.
        given = Given(tuple(range(8)), (0.2,) + (0.05,) * 7, set(), ())
        self.assertEqual(
            list(choose(given, "evidence", 0, [(0, (-2,) * 8)] * 2)), [0, 1]
        )


if __name__ == "__main__":
    unittest.main()
