"""Check the integrals by direct action enumeration and independent quadrature."""

import unittest
from fractions import Fraction as F
from itertools import combinations, pairwise, product

from control import (
    FEEDBACK,
    GAINS,
    WIDTHS,
    critic,
    first,
    grid,
    integrate,
    probes,
    regret,
    tail,
    weighted_mode,
)


def direct(x, b, points, name):
    def pay(actions):
        u, v = actions
        return u**2 + v**2 + (x + u + b * v) ** 2

    def pay_first(u):
        return pay((u, -F(2, 5) * (x + u)))

    if name == "Pair":
        u, _ = min(product(points, repeat=2), key=pay)
    elif name == "Exact":
        u = min(points, key=pay_first)
    else:
        k = 1 if name == "Hold" else F(1, 2)
        u = min(points, key=lambda a: a**2 + k * (x + a) ** 2)
    best = x**2 / (2 + b**2)
    return pay_first(u) - best, min(pay((u, v)) for v in points) - best


def breaks(b, points):
    # Within each choice rule all quadratics have the same leading coefficient.
    knots = {F(-1), F(1)}
    lines = [[(u + b * v, u * u + v * v) for u, v in product(points, repeat=2)]]
    for k in (1, F(1, 2), 1 / (1 + b * b)):
        lines.append([(u, u * u / k) for u in points])
    for choices in lines:
        for (a, p), (c, q) in combinations(choices, 2):
            if a != c:
                x = (c**2 + q - a**2 - p) / (2 * (a - c))
                if -1 < x < 1:
                    knots.add(x)
    return sorted(knots)


def quadrature(b, points, name):
    knots = breaks(b, points)
    out = [F(0), F(0)]
    for left, right in pairwise(knots):
        # Interior nodes avoid all switch points. This rule integrates quadratics.
        h = right - left
        for i, w in enumerate((2, -1, 2), 1):
            row = direct(left + h * i / 4, b, points, name)
            for j, cost in enumerate(row):
                out[j] += cost * w * h / 6
    return tuple(out)


class TestControl(unittest.TestCase):
    def test_exact_integral(self):
        for m, b, name in product((2, 4), GAINS, ("Hold", "Blind", "Pair", "Exact")):
            points, _ = grid(m)
            self.assertEqual(integrate(points, b, name), quadrature(b, points, name))

    def test_feedback_and_information(self):
        for x, u in product(grid(4)[0], repeat=2):
            y = x + u
            costs = []
            for b in GAINS:
                self.assertEqual(FEEDBACK, b / (1 + b**2))
                optimum = x**2 * first(b)
                j = u**2 + tail(y, -FEEDBACK * y, b)
                self.assertEqual(j - u**2, critic(y, b, True))
                self.assertEqual(
                    j - optimum, (1 + 1 / (1 + b**2)) * (u + x * first(b)) ** 2
                )
                costs.append(j - optimum)
            self.assertEqual(sum(costs) / 2, F(3, 2) * (u + x / 3) ** 2 + x**2 / 36)

    def test_deeper_can_hurt(self):
        scores = regret(F(1, 8), GAINS[0], grid(2)[0])
        self.assertEqual((scores[0].root_excess, scores[0].joint_excess), (0, 0))
        self.assertEqual(
            (scores[1].root_excess, scores[1].joint_excess), (F(1, 5), F(1, 8))
        )
        for c in (F(1), F(1, 4)):
            wins = [weighted_mode(costs, (1, 1), 4, c) for _, costs in probes()]
            self.assertEqual(wins, [1, 0, 0, 0])

    def test_physical_masses(self):
        for m in WIDTHS:
            points, weights = grid(m, "Mass")
            t = [F(2 * j - m, m) for j in range(m + 1)]
            bounds = [x + (1 - x**2) / 4 for x in t]
            for j, u in enumerate(points):
                self.assertTrue(bounds[j] < u < bounds[j + 1])
                self.assertEqual(
                    (bounds[j + 1] - bounds[j]) / 2, F(weights[j], sum(weights))
                )
        points, weights = grid(2, "Mass")
        costs = tuple(u**2 + critic(u - F(1, 2), GAINS[0], True) for u in points)
        self.assertEqual(costs[0] - costs[1], F(1, 8))
        self.assertEqual(weighted_mode(costs, weights, 2, F(1)), 0)
        self.assertEqual(weighted_mode(costs, weights, 2, F(1, 4)), 1)
        self.assertEqual(weighted_mode(costs, (1, 1), 2, F(1)), 1)


if __name__ == "__main__":
    unittest.main()
