"""Closed forms and independent Bellman checks for the serial oracle."""

import math
import unittest
from decimal import Decimal as D
from decimal import Inexact, localcontext
from itertools import product

import interval
from oracle import _decision, solve

# One row of successor probabilities for each state.
TRANSITIONS = {
    "Reset": ((0.25, 0.5), (0.5, 0.75)),
    "Stay": ((0.0, 1 / 64), (63 / 64, 1.0)),
    "Flip": ((1.0, 63 / 64), (1 / 64, 0.0)),
    "Wait": ((0.0, 0.0), (0.0, 1.0)),
    "Switch": ((0.0, 1.0), (1.0, 0.0)),
}


class Local(unittest.TestCase):
    def test_constructed_policy(self):
        # At gap 3/8 and penalty 1/4, a prior 1/8 gives equal probabilities.
        y = _decision(D(1), D("1.375"), D("0.125"), 4)
        self.assertEqual(y, (D("1.1875"), D("0.5"), D("0.375")))
        self.assertEqual(_decision(D(6), D("6.375"), D("0.125"), 4), (y[0] + 5, *y[1:]))
        z = _decision(D("1.375"), D(1), D("0.875"), 4)
        self.assertEqual(z, (y[0], 1 - y[1], -y[2]))
        self.assertEqual(_decision(D(7), D(7), D("0.125"), 64), (7, D("0.125"), 0))

    def test_extreme_gap(self):
        with localcontext() as ctx:
            ctx.prec = 90
            value, mass, gap = _decision(D(0), D("-1e40"), D("0.625"), 4096)
            self.assertGreater(mass, 0)
            self.assertLess(mass, D("1e-40"))
            self.assertLess(
                abs(mass - D("0.625") - gap * 4096 * mass * (1 - mass)), D("1e-80")
            )
            self.assertEqual(value, mass * gap)

    def test_wait_terminal(self):
        # Independent larger eigenvalue at gap 3/4 with uniform prior.
        (row,) = solve("Wait", 1, 4)
        self.assertEqual(row[0], (0.0, 0.5, 0.0))
        x = math.sqrt(10) + 2
        self.assertAlmostEqual(row[1][0], x / 8)
        self.assertAlmostEqual(row[1][1], x / 6)
        self.assertEqual(row[1][2], 0.75)


class Graph(unittest.TestCase):
    def test_equations(self):
        h = 35
        for family, inv in product(TRANSITIONS, (4, 64, 4096)):
            rows = solve(family, h, inv)
            self.assertEqual(len(rows), h)
            v0, v1 = 0.0, 1.0
            for t in reversed(range(h)):
                self.assertEqual(len(rows[t]), 2)
                for s, (v, p, g) in enumerate(rows[t]):
                    self.assertTrue(all(type(z) is float for z in (v, p, g)))
                    self.assertTrue(0 < p < 1)
                    q = []
                    for a, prob in enumerate(TRANSITIONS[family][s]):
                        if family == "Wait":
                            reward = -s * a / (4 * h)
                            prior = 0.5
                        elif family == "Switch":
                            sign = (-1) ** (t // 17)
                            reward = s * (16 * sign + (13 * t) % 11 - 5) / 256 - a / 2
                            prior = 0.5
                        else:
                            reward = ((17 * t + 11 * s + 7 * a) % 23 - 11) / 16
                            prior = ((5 * t + 3 * s) % 7 + 1) / 8
                        q.append(reward + v0 + prob * (v1 - v0))
                    self.assertAlmostEqual(g, q[1] - q[0], delta=2e-15)
                    self.assertAlmostEqual(v, q[0] + p * g, delta=2e-15)
                    self.assertAlmostEqual(
                        p - prior, inv * g * p * (1 - p), delta=1e-12
                    )
                v0, v1 = (r[0] for r in rows[t])

    def test_wait_extra_price(self):
        for h in (1, 16, 32, 128, 512, 2048):
            last = solve("Wait", h, 4 * h)[-1][1]
            self.assertEqual(last[2], 1 - 1 / (4 * h))
            self.assertAlmostEqual(last[0], last[1] * last[2])
        with self.assertRaises(ValueError):
            solve("Switch", 32, 128)
        with self.assertRaises(ValueError):
            solve("Wait", 32, 512)

    def test_long_horizon(self):
        # The reference tuple was independently enclosed on a dyadic grid.
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.traps[Inexact] = True
            root = solve("Flip", 2048, 4096)[0][1]
            self.assertEqual(ctx.prec, 6)
            self.assertTrue(ctx.traps[Inexact])
        self.assertEqual(
            root, (624.5930163379925, 0.9997211840268027, 0.43769467887859703)
        )

    def test_certificate(self):
        self.assertEqual(len(set(interval.models())), 64)
        for key in (("Wait", 8, 32), ("Switch", 32, 4)):
            rows = solve(*key)
            interval.check(key, rows)
            rows[0] = ((rows[0][0][0] + 1e-8, *rows[0][0][1:]), rows[0][1])
            with self.assertRaises(ArithmeticError):
                interval.check(key, rows)

    def test_inputs(self):
        for family in ("flip", "Unknown", None, []):
            with self.assertRaises(ValueError):
                solve(family, 32, 64)
        for horizon in (False, True, 0, -1, 2049, 32.0):
            with self.assertRaises(ValueError):
                solve("Reset", horizon, 4)
        for inverse in (0, True, -1, 4.0, 8, "64", None):
            with self.assertRaises(ValueError):
                solve("Stay", 128, inverse)


if __name__ == "__main__":
    unittest.main()
