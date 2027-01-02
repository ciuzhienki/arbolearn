"""Check the two distinct post hoc lower-tail estimands on synthetic pairs."""

import unittest
from statistics import median

from tails import lower, quantile, tally


class Tails(unittest.TestCase):
    def test_exact_mass(self):
        v = list(range(224))
        self.assertAlmostEqual(lower(v, v), (sum(range(22)) + 0.4 * 22) / 22.4)
        self.assertEqual(lower([2, 7, 15], [0, 0, 1]), 4.5)
        self.assertEqual(quantile(v, 50), median(v))
        self.assertAlmostEqual(quantile(v, 5), 11.15)
        self.assertEqual(tally([0, 0.025, -0.025]), (3, 1, 1, 1, 1, 1))

    def test_histories_can_switch(self):
        first = [2, 5]
        second = [4, 1]
        diff = [x - y for x, y in zip(first, second, strict=True)]
        self.assertGreater(lower(first, first), lower(second, second))
        self.assertEqual(lower(first, diff) - lower(second, diff), -2)
        self.assertEqual(lower(diff, diff), -2)


if __name__ == "__main__":
    unittest.main()
