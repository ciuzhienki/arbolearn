# usage: python3 -BS test_mechanism.py
"""Two small counterexamples for the separate accounting appendix."""

import unittest
from fractions import Fraction

import mechanism


class Differences(unittest.TestCase):
    def test_mixed_effect(self):
        data = {
            (0, False): (0, 0),
            (0, True): (3, 1),
            (1, False): (4, 0),
            (1, True): (5, 0),
        }
        row = mechanism.changes(Fraction(1, 16), [(1, 16), (4, 32)], data, True)
        self.assertEqual(row, (1, 1, 0, 3, 4, 5, -2, 1, 0, 0, -1))
        self.assertEqual(mechanism.changes(Fraction(1, 16), [], {}, False), (0,) * 11)

    def test_unchanged_trigger(self):
        data = {(0, True): (-20, 0.01), (1, True): (-21, 0.01)}
        row = mechanism.changes(Fraction(1, 16), [(0, 0), (2, 16)], data, True)
        self.assertEqual(row, (1, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0))
        self.assertEqual(mechanism.masks([(0, 16)] * 6, Fraction(1, 16)), (7, 0))


if __name__ == "__main__":
    unittest.main()
