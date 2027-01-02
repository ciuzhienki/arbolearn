"""Sanity checks for the exact two-round evaluator."""

import unittest
from fractions import Fraction

from review import allocate, effects, score, visits


def constant(guess):
    return (guess, 0, 1, *([guess] * 4), *([0] * 4), *([1] * 4))


class TestStrategies(unittest.TestCase):
    def test_truthful_play_and_an_informative_cue(self):
        public = list(constant(1))
        public[3:7] = [0, 0, 1, 1]
        private = constant(0)
        g, r, honest, truth, gs, rs = score(1, public, private)
        self.assertAlmostEqual(gs, 0.26)
        self.assertAlmostEqual(g, (0.8 + 0.9) / 2 - 0.26 / 16)
        self.assertAlmostEqual(g, honest)
        self.assertAlmostEqual(r, 0.925)
        self.assertAlmostEqual(truth, 1.0)
        self.assertEqual(rs, 0)

    def test_both_coordinates_include_switching(self):
        policies = (0, 0, 0, *([1] * 12))
        g, r, *_, gs, rs = score(0, policies, policies)
        self.assertAlmostEqual(g, 1 - 1 / 16)
        self.assertAlmostEqual(r, 0.5 - 1 / 16)
        self.assertAlmostEqual(gs, 1.0)
        self.assertAlmostEqual(rs, 1.0)
        self.assertTrue(
            all(
                max(map(abs, row[2:])) < 1e-12 for row in effects(0, policies, policies)
            )
        )

    def test_exact_reach_rounding(self):
        self.assertEqual(
            allocate([Fraction(i, 9) for i in [1, 1, 1, 6]]), [19, 19, 18, 72]
        )
        first = [Fraction(0), Fraction(1), Fraction(0)]
        counts = visits(0, 8, "reach", first)
        self.assertEqual(counts[:7], [32, 48, 16, 79, 8, 33, 8])
        self.assertEqual(sum(counts[7:]), 256)
        with self.assertRaises(ValueError):
            allocate([Fraction(1, 2)])


if __name__ == "__main__":
    unittest.main()
