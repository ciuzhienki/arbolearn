# usage: python3 -BS test_order.py
"""Check both strict preferences with exact fractions and one rounding at a time."""

import math
import struct
import unittest
from fractions import Fraction
from itertools import islice
from pathlib import Path
from runpy import run_path

U = Fraction(1, 2**24)
SHIFTS = (-2, -1, 2, 2, 2, 2, 2, 0, 2)


def narrow(x):
    value = float(x)
    if x != value:
        raise ValueError("the test requires an exact binary64 input")
    return struct.unpack("<f", struct.pack("<f", value))[0]


class Choices(unittest.TestCase):
    def test_mean_crosses_float32_midpoint(self):
        weights = [1 + k * U for k in SHIFTS]
        self.assertEqual(weights, list(map(narrow, weights)))
        mean = sum(weights) / 9
        self.assertEqual(mean, 1 + U)
        current = float(weights[0])
        for n, x in enumerate(weights[1:], 2):
            current += (1.0 / n) * (float(x) - current)
        self.assertEqual(current, math.nextafter(float(mean), math.inf))
        self.assertEqual(narrow(mean), 1)
        self.assertEqual(narrow(current), 1 + 2 * U)
        with self.assertRaises(ValueError):
            narrow(mean + Fraction(1, 2**53))

    def test_all_sources_choose_the_same_action(self):
        cycle = (Fraction(1, 8), Fraction(1, 8), Fraction(-1, 4))
        self.assertEqual(sum(cycle), 0)
        for k, z in zip(SHIFTS, cycle * 3, strict=True):
            self.assertGreater(z * z + (k - 1) * U, 0.01562)
            self.assertGreater(z * z + U / 4, 0.01562)

    def test_sampler_position(self):
        words = run_path(str(Path(__file__).resolve().parents[1] / "replay.py"))[
            "words"
        ]
        stream = list(islice(words(37), 65))
        bits = "".join(str(x >> 63) for x in stream)
        self.assertEqual(bits[53:], "010100100110")
        self.assertEqual(bits[:12], "010110011000")

    def test_projection_order(self):
        left = narrow(narrow(1 + U / 2) - 1)
        grouped = narrow(narrow(1 - 1) + U / 2)
        self.assertEqual(left, 0)
        self.assertEqual(grouped, U / 2)


if __name__ == "__main__":
    unittest.main()
