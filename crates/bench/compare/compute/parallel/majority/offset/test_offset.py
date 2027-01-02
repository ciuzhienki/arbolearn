"""Check the shifted binary law independently of the contest implementation."""

import math
import random
import unittest
from fractions import Fraction as F

from offset import Plan, plan


class Tape:
    """Supply a finite prefix of the independent uniform bits."""

    def __init__(self, *words):
        self.words = iter(words)

    def getrandbits(self, width):
        word = next(self.words)
        if not 0 <= word < 1 << width:
            raise AssertionError((width, word))
        return word


def majority(n, probability):
    return sum(
        math.comb(n, k) * probability**k * (1 - probability) ** (n - k)
        for k in range(n // 2 + 1, n + 1)
    )


def posterior(prior, d):
    # Solve the first-order condition on (0,1), without the proposed mixture.
    lo, hi = F(0), F(1)
    for _ in range(55):
        q = (lo + hi) / 2
        if (q - prior) / (q * (1 - q)) <= d:
            lo = q
        else:
            hi = q
    return (lo + hi) / 2


class Offset(unittest.TestCase):
    def test_conditional_majorities_and_query_gate(self):
        # b=1/5, v=2/5 and g=16/25 give a rational activation and stopping law.
        stop, active = F(16, 25), F(3, 5)
        power, query = F(1), F(0)
        xs = (-1, F(-1, 2), 0, F(1, 3), 1)
        laws = dict.fromkeys(xs, (1 - active) / 2)
        for j in range(29):
            n = 2 * j + 1
            mass = active * stop * power
            query += mass * (1 - majority(n, F(1, 3)))
            for x in xs:
                laws[x] += mass * majority(n, F(2 + x, 3))
            power *= 1 - stop
        self.assertEqual(laws[1] - laws[-1], query)
        for x in xs:
            y = (1 + 2 * x) / 5
            expected = (1 + y / math.sqrt(16 / 25 + y**2)) / 2
            self.assertLess(
                abs(float(laws[x]) - expected), float(active * power) + 1e-15
            )

    def test_integral_and_endpoint_normalization(self):
        # For a fixed gap the integrand is monotone, so endpoint sums enclose it.
        for p, center, radius in (
            (F(1, 2), 0, 2),
            (F(1, 10), 1, 2),
            (F(7, 8), -2, 3),
        ):
            c = 2 * p - 1
            for x in (-1, F(-1, 4), 0, 1):
                d = center + radius * x
                grid = [c + F(k, 128) * d for k in range(129)]
                f = [(1 + b / math.sqrt(1 - c**2 + b**2)) / 2 for b in grid]
                limits = math.fsum(f[1:]) / 128, math.fsum(f[:-1]) / 128
                actual = posterior(p, d)
                self.assertTrue(min(limits) - 1e-15 <= actual <= max(limits) + 1e-15)

    def test_forced_branches(self):
        # Pick a point well inside each interval to avoid any extra refinement.
        low, mid, high = 128, 32768, 65100
        p = F(4, 5)
        self.assertEqual(plan(p, 0, 1, Tape(mid, high, 0)), Plan(-1, 0))
        self.assertEqual(plan(p, 0, 1, Tape(mid, low, low, low)), Plan(1, 0))
        self.assertEqual(plan(1 - p, 0, 1, Tape(mid, low, low, low)), Plan(-1, 0))
        tape = Tape(mid, low, high, low, high, low, high)
        mixed = plan(p, 0, 1, tape)
        self.assertEqual(mixed, Plan(1, 2))
        self.assertEqual(mixed.decide([-1, -1]), -1)
        self.assertEqual(mixed.decide([-1, 1]), 1)
        tape = Tape(mid, low, high, low, low, low)
        self.assertEqual(plan(p, 0, 1, tape), Plan(1, 0))
        self.assertEqual(plan(F(1, 2), 0, 1, Tape(mid, low, low, low)), Plan(0, 1))

    def test_unequal_prior_thresholds(self):
        # At s near 1/2, activation, stopping, and a public vote have cutoffs near 0.809, 0.346, and 0.545.
        low, mid, high = 128, 32768, 65100
        p = F(4, 5)
        self.assertEqual(plan(p, 0, 1, Tape(mid, 51118, low, high)), Plan(0, 1))
        self.assertEqual(
            plan(p, 0, 1, Tape(mid, low, 26214, low, high, low, high)), Plan(1, 2)
        )
        self.assertEqual(plan(p, 0, 1, Tape(mid, low, low, mid)), Plan(1, 0))
        # Reflect a shift large enough to change the public sign.
        self.assertEqual(plan(p, -2, 1, Tape(mid, low, low, low)), Plan(-1, 0))
        self.assertEqual(plan(1 - p, 2, 1, Tape(mid, low, low, low)), Plan(1, 0))
        # First draw straddles the activation threshold. Both cells must refine.
        self.assertEqual(
            plan(F(1, 2), 0, 1, Tape(mid, 29308, high, low, low, low)), Plan(0, 1)
        )

    def test_known_gap_and_invalid_inputs(self):
        self.assertEqual(plan(F(1, 5), 0, 0, Tape(5000)), Plan(1, 0))
        self.assertEqual(plan(F(1, 5), 0, 0, Tape(50000)), Plan(-1, 0))
        for p, r in ((1, 1), (0, 1), (F(1, 3), -1)):
            with self.assertRaises(ValueError):
                plan(p, 0, r, Tape())
        for votes in ([], [0], [1, -1]):
            with self.assertRaises(ValueError):
                Plan(0, 1).decide(votes)

    def test_coupled_pivotal_events(self):
        # Reflect public scores and prior. Both plans must reserve identical work.
        for seed in range(72):

            def request(p, shift, seed=seed):
                return plan(p, shift, F(3, 2), random.Random(seed))

            a = request(F(1, 3), 1)
            b = request(F(2, 3), -1)
            self.assertEqual(a.calls, b.calls)
            if a.calls:
                self.assertEqual(a.fixed, -b.fixed)
            for ballot in (a, b):
                high = ballot.decide([1] * ballot.calls)
                low = ballot.decide([-1] * ballot.calls)
                self.assertEqual(high - low, 2 * bool(ballot.calls))


if __name__ == "__main__":
    unittest.main()
