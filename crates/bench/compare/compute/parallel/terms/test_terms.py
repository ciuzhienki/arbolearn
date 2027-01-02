"""Offline checks with known answers and a rational whole-graph reference."""

import math
import unittest
from fractions import Fraction
from itertools import permutations
from sys import float_info

from replay import cases, menu, reference
from terms import score

TINY = 2.0**-1074
HUGE = float_info.max


class Terms(unittest.TestCase):
    def test_graph_domain(self):
        for name, graph, target, _ in cases():
            value = graph["states"][1][0]
            rows = graph["outcomes"][1:]
            self.assertEqual(score(rows, (0, value)), target, name)
            for rule in ("prior", "max", "forward", "reverse"):
                result = reference.solve(graph, rule)
                self.assertEqual(result["q"][1], target, f"{name} {rule}")

    def test_offset_sources(self):
        first, second = (1 / 5) / (1 + 1 / 5), 1 / (1 + 1 / 5)
        # Even exact products of the stored probabilities leave an error.
        self.assertEqual((5 * Fraction(first) - Fraction(second)) * 2**60, 64)
        self.assertEqual((5 * first - second) * 2**60, 128)

    def test_lost_weight(self):
        b = math.nextafter(7.0, math.inf)
        self.assertEqual(1.0 / b, 1.0 / 7.0)
        # Even the first scaling by the larger mass has already lost the distinction.
        first = 7 * 2**60
        second = -(2**60)
        for w, choice in [(7.0, 1), (b, 0)]:
            rows = [(1, first, 0, 1), (w, second, 0, 1)]
            q = score(rows, [0, 0])
            self.assertEqual(
                q, float((first + Fraction(w) * second) / (1 + Fraction(w)))
            )
            self.assertEqual(int(q > -64), choice)

    def test_constants(self):
        for x in (0.1, -0.1, TINY, -TINY, HUGE):
            for weights in ((1,), (1, 1, 1), (0.2, 3, 7), (HUGE, HUGE)):
                rows = ((w, x, 0, 0) for w in weights)
                self.assertEqual(score(rows, [0]), x)

    def test_single_continuation(self):
        d = 1.0 - 2.0**-53
        v = 1.0 + 2.0**-52
        self.assertEqual(-1 + d * v, 0)
        self.assertEqual(score([(1, -1, d, 0)], [v]), 2.0**-53 - 2.0**-105)

    def test_signed_discounts_and_scaling(self):
        values = (1.5, -2.25)
        rows = [(0.2, -1.1, 0.4, 1), (5, 0.3, -1, 0), (1.25, -4, 0.97, 1)]
        q = sum(
            Fraction(w) * (Fraction(r) + Fraction(d) * Fraction(values[j]))
            for w, r, d, j in rows
        ) / sum(Fraction(r[0]) for r in rows)
        for power in (-900, 0, 900):
            for order in permutations(rows):
                shifted = ((math.ldexp(w, power), r, d, j) for w, r, d, j in order)
                self.assertEqual(score(shifted, values), float(q))

    def test_normalization_boundary(self):
        # Exact total two makes TINY / total the midpoint between zero and TINY.
        masses = [TINY, TINY, *(2.0**i for i in range(-1073, 1))]
        rows = [(w, 1, 0, 1) for w in masses]
        with self.assertRaises(ArithmeticError):
            score(rows, [0, 0])
        self.assertEqual(score(rows[1:], [0, 0]), 1)
        for w in (2.0, math.nextafter(2.0, math.inf)):
            tiny = [(TINY, 1, 0, 1), (w, 1, 0, 1)]
            with self.assertRaises(ArithmeticError):
                reference.solve(menu(0, tiny), "max")
            with self.assertRaises(ArithmeticError):
                score(tiny, [0, 0])

    def test_finite_outputs(self):
        rows = [(1, 1.2e308, 1, 1)]
        with self.assertRaises(OverflowError):
            score(rows, [0, 1.2e308])
        with self.assertRaises(OverflowError):
            reference.solve(menu(0, rows, 1.2e308), "max")
        self.assertEqual(score([(1, HUGE, 1, 0), (1, -HUGE, -1, 0)], [HUGE]), 0)

    def test_gap(self):
        self.assertGreater(10 / 1e308, float_info.min)
        self.assertTrue(0 < 1 / 1e308 < float_info.min)

    def test_invalid(self):
        for row in (
            (0, 1, 1, 0),
            (1, 1, 2, 0),
            (1, 1, 0, -1),
            (1, math.inf, 0, 0),
            (True, 1, 0, 0),
        ):
            with self.assertRaises(ValueError):
                score([row], [0])
        with self.assertRaises(ValueError):
            score([], [0])


if __name__ == "__main__":
    unittest.main()
