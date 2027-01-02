# usage: python3 -BS test_review.py
"""Small offline checks for the independent trust study."""

import unittest

from reconstruct import Given, choose, history, schedule, variants
from review import exact_upper, gate, median_range


class TrustTests(unittest.TestCase):
    def test_equal_visits_across_observed_destinations(self):
        labels = "ACCDBCDE"
        visits = schedule(labels)
        self.assertEqual(len(visits), 56)
        self.assertEqual(
            [sum(labels[i] == k for i in visits) for k in "ABCDE"], [12, 11, 11, 11, 11]
        )
        self.assertEqual([visits.count(i) for i in (1, 2, 5)], [4, 4, 3])

    def test_development_limits(self):
        rows = list(history(501, False))
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0].prefix[4:7], ["170", "98", "168"])
        self.assertEqual(len(variants(None, 12)), 27)
        chosen = {12: (0, 8, 1)}
        self.assertEqual(len(variants(chosen, 12)), 11)
        self.assertEqual(variants(chosen, 12)["practice"], ("practice", 8))

    def test_retreat_after_a_miss(self):
        given = Given(tuple(range(8)), (0.9,) + (0.5,) * 7, set(), ())
        steps = [(0, (-2,) * 8)] * 2
        self.assertEqual(list(choose(given, "evidence", 0, steps)), [0, 1])
        self.assertEqual(list(choose(given, "source", 0, steps)), [0, 0])
        self.assertEqual(list(choose(given, "drop", 0, steps)), [0, 1])

    def test_mean_and_tail_boundaries(self):
        self.assertTrue(gate(0, 0, 0, 0, -0.01, True))
        self.assertFalse(gate(0, 0, 0, 0, 0, True))
        self.assertFalse(gate(-0.02, 0.1, 0.05, -0.1, -0.01, False))
        self.assertFalse(gate(0.01, 0.1, 0.01, -0.01, 0, False))
        self.assertAlmostEqual((1 - exact_upper(0)) ** 384, 0.05 / 80)
        self.assertGreater(exact_upper(1), exact_upper(0))
        self.assertEqual(exact_upper(384), 1)
        lo, hi = median_range(list(range(768)))
        self.assertEqual(lo + hi, 767)
        self.assertTrue(300 < lo < 384 < hi < 468)


if __name__ == "__main__":
    unittest.main()
