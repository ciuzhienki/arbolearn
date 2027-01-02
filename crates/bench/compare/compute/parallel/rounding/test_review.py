"""Small checks that need only Python's standard library."""

import math
import unittest
from fractions import Fraction

from review import cases, tied


def online(samples):
    mean = samples[0]
    for count, sample in enumerate(samples[1:], 2):
        mean += ((0.5 * sample - 0.5 * mean) / count) * 2
    return mean


class Rounding(unittest.TestCase):
    def test_six_visits(self):
        a, b = (-1, 1, 1), (1, 0, 0)
        for samples in (a, b):
            self.assertEqual(Fraction(sum(samples), len(samples)), Fraction(1, 3))
            self.assertEqual(sum(samples) * (1 / len(samples)), 1 / 3)
        self.assertEqual(online(a), 1 / 3)
        self.assertEqual(online(b), math.nextafter(1 / 3, math.inf))

    def test_tie_requires_equal_counts_sums_and_priors(self):
        samples = [((0,), 1), ((1,), 1)]
        self.assertTrue(tied([1, 1], samples, 0, 1))
        self.assertFalse(tied([1, 2], samples, 0, 1))
        self.assertFalse(tied([1, 1], samples + [((0, 0), 0)], 0, 1))
        self.assertFalse(tied([1, 1], [((0,), 1), ((1,), 2)], 0, 1))

    def test_index(self):
        keys = [key for _, key in cases()]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 31)
        self.assertEqual(sum(k[-1] == "T16" for k in keys), 21)
        self.assertEqual(sum(k[:2] == (4, 128) for k in keys), 10)


if __name__ == "__main__":
    unittest.main()
