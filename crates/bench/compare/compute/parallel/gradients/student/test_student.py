"""Offline probes for the shared student and the independent rank certificate."""

import math
import unittest

from data import Example
from evaluate import metrics
from ranking import floor
from records import Menu
from selection import exponent, gain, probabilities


class StudentTests(unittest.TestCase):
    def setUp(self):
        self.e = Example(Menu("test0", 0, 0, (), (2, 4), 0, (0, 0), ()))

    def test_trigger(self):
        w = [0.0] * 49
        self.assertEqual(floor(w), 1)
        self.assertAlmostEqual(gain(self.e, probabilities(self.e, w)), 0.0)
        w[8] = 1.0
        w[40] = -4.0
        self.assertEqual(floor(w), -3)
        p = probabilities(self.e, w)
        self.assertGreater(p[0], p[1])

    def test_temperature(self):
        self.assertAlmostEqual(exponent([self.e]), 1.0)
        self.e.pi = [0.5, 0.5]
        self.assertAlmostEqual(exponent([self.e]), 0.0)
        self.e.pi = [0.01, 0.99]
        self.assertAlmostEqual(exponent([self.e]), 2.0)

    def test_exact_head(self):
        w = [0.0] * 49
        w[0] = -8.0
        w[40] = 0.25
        self.assertEqual(floor(w), 0.75)
        actual = probabilities(self.e, w)
        reference = probabilities(self.e, 0.75)
        self.assertLess(math.dist(actual, reference), 1e-14)
        self.assertEqual(metrics(self.e, w)["regret"], 0.0)

    def test_anchored_residual(self):
        # A detached target represents the gradient for this one evaluation.
        for n, b, g, z in ((13, 2, 1.2, -1.0), (9, 3, -0.7, 0.3)):
            target = z - n * g / (2 * b)
            self.assertAlmostEqual(2 * (z - target) / n, g / b)
            self.assertNotEqual(2 * (z + 1 - target) / n, g / b)


if __name__ == "__main__":
    unittest.main()
