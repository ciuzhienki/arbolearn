# usage: python3 -BS test_calibration.py
"""Independent checks on raw outcomes, without a fitted model or archive."""

import sys
import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from calibration import Result, balanced, candidates, independent

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
HALF = Q(1, 2)


def evaluate(paths):
    """Average score decisions and check the gap separately under each law."""
    mean = defaultdict(int)
    correct = ties = mse = 0
    for (theta, s), prob, estimate in paths:
        mean[theta, s] += 4 * prob * estimate
        correct += prob * (int(theta * estimate > 0) + HALF * int(estimate == 0))
        ties += prob * int(estimate == 0)
        mse += prob * (estimate - Q(theta, 4)) ** 2
    for key in PAIRS:
        if mean[key] != Q(key[0], 4):
            raise AssertionError("biased conditional gap")
    return Result(correct, ties, mse)


def raw(schedule, stats):
    """Keep X, A and Y, looking at all three at every step."""
    n = len(schedule)
    for path in product(product(SIGNS, repeat=3), repeat=n):
        mass = {k: Q(1, 4) for k in PAIRS}
        ridge = predict = 0
        for t, (x, a, y) in enumerate(path):
            belief = sum(s * m for (_, s), m in mass.items()) / sum(mass.values())
            predict += a * (y - HALF * x * schedule[t] * belief)
            ridge += a * (y - x * Q(sum(i * j for i, _, j in path[:t]), t + 1))
            for theta, s in PAIRS:
                expectation = Q(theta * a, 4) + HALF * s * schedule[t] * x
                mass[theta, s] *= (1 + y * expectation) / 8
        contrast = sum(a * y for _, a, y in path)
        nuisance = sum(a * x for x, a, _ in path)
        leave = 0
        for t, (x, a, y) in enumerate(path):
            rest = sum(i * j for k, (i, _, j) in enumerate(path) if t != k)
            leave += a * (y - x * Q(rest, n - 1))
        belief = sum(theta * m for (theta, _), m in mass.items()) / sum(mass.values())
        for key, prob in mass.items():
            for name, score in (
                ("Ridge", ridge),
                ("Predict", predict),
                ("Leave", leave),
            ):
                stats[name].append((key, prob, score / n))
            for name in ("Zero", "Raw", "Fixed", "Informed"):
                coefficient = stats["results"][name].coefficient
                if name == "Informed":
                    coefficient *= key[1]
                stats[name].append((key, prob, (contrast - nuisance * coefficient) / n))
            stats["Exact"].append((key, prob, belief))


class Calibration(unittest.TestCase):
    def test_all_estimators_from_raw_observations(self):
        schedule = (1, 0, -1)
        rows = independent(schedule)
        stats = defaultdict(list, results=rows)
        raw(schedule, stats)
        norm = 4 * sum(p * m**2 for _, p, m in stats["Exact"])
        stats["Exact"] = [(k, p, m / norm) for k, p, m in stats["Exact"]]
        for name, row in rows.items():
            self.assertEqual(
                evaluate(stats[name]), row._replace(coefficient=None), name
            )

    def test_all_constant_decisions(self):
        sums = tuple(product(range(-6, 7, 2), repeat=2))

        def decisions(k):
            return tuple((u > k * w) - (u < k * w) for u, w in sums)

        # Here every breakpoint is a multiple of 1/6 within [-3, 3].
        grid = {decisions(Q(i, 12)) for i in range(-37, 38)}
        self.assertEqual({decisions(k) for k in candidates(6)}, grid)

    def test_balanced_cost(self):
        schedule = (1, 1, 0, -1)
        for pattern in ((1, -1), (1, -1, -1, 1)):
            paths = []
            blocks = len(schedule) // len(pattern)
            for key in PAIRS:
                for signs in product(SIGNS, repeat=blocks):
                    w = [c * a for c in signs for a in pattern]
                    for y in product(SIGNS, repeat=len(schedule)):
                        prob = Q(1, 4 * 2**blocks)
                        for a, f, r in zip(w, schedule, y, strict=True):
                            # Fix X = +1 throughout by symmetry.
                            prob *= HALF * (
                                1 + r * (Q(key[0] * a, 4) + HALF * key[1] * f)
                            )
                        score = sum(a * r for a, r in zip(w, y, strict=True))
                        paths.append((key, prob, Q(score, len(schedule))))
            self.assertEqual(evaluate(paths), balanced(schedule, pattern))

    def test_action_and_reward_leaks(self):
        # At the first observation, two equally likely states have opposite gaps.
        laws = ((1, Q(3, 10)), (0, -Q(1, 5)))
        clean = leaked = 0
        for x, gap in laws:
            for a in SIGNS:
                y = a * gap
                clean += a * y / 4
                leaked += a * (y - x * x * y / (1 + x * x)) / 4
        self.assertEqual((clean, leaked), (Q(1, 20), -Q(1, 40)))

        # Now Y = 0 identically. Only the new action enters the denominator.
        p = Q(4, 5)
        c_plus, c_minus = 1 / (2 + (1 - p) ** 2), 1 / (2 + p**2)
        self.assertEqual(p * (1 - p) * (c_minus - c_plus), -Q(10, 561))

    def test_leave_one_out_leaks_future_feedback(self):
        # X1 = 1, Y1 = 0, X2 = A1, Y2 = 1. Both gaps are zero.
        leave = online = 0
        for a, b in PAIRS:
            leave += Q(a * (-a) + b, 8)
            online += Q(b, 8)
        self.assertEqual((leave, online), (-HALF, 0))

    def test_variance_and_greedy_accuracy_disagree(self):
        leaves = ((1, Q(1, 10)), (1, Q(1)), (-1, -Q(1, 10)), (-1, -Q(1, 10)))
        midpoint = sum(y for _, y in leaves) / 4
        scores = []
        for c in (0, midpoint):
            values = [a * (y - c) for a, y in leaves]
            mean = sum(values) / 4
            variance = sum((z - mean) ** 2 for z in values) / 4
            scores.append((mean, variance, Q(sum(z > 0 for z in values), 4)))
        self.assertEqual(scores[0], (Q(13, 40), Q(243, 1600), Q(1)))
        self.assertEqual(scores[1], (Q(13, 40), Q(81, 800), Q(3, 4)))

    def test_three_action_gradient(self):
        q = (Q(1, 6), Q(1, 2), Q(1, 3))
        rho = (Q(1, 9), Q(2, 9), Q(2, 3))
        y = (Q(1, 4), -Q(2, 3), -Q(1, 4))
        expected = sum(p * r for p, r in zip(q, y, strict=True))
        cap = 2 * max(p / b for p, b in zip(q, rho, strict=True)) ** 2
        for a in range(3):
            norm = sum((int(i == a) - q[i]) ** 2 for i in range(3))
            self.assertEqual(norm, 1 - 2 * q[a] + sum(p**2 for p in q))
            self.assertLessEqual(norm * (q[a] / rho[a]) ** 2, cap)
        for c in (-1, Q(1, 3), 1):
            for i in range(3):
                average = sum(
                    rho[a] * q[a] / rho[a] * (int(i == a) - q[i]) * (y[a] - c)
                    for a in range(3)
                )
                self.assertEqual(average, q[i] * (y[i] - expected))

    def test_weighted_potential(self):
        for h, s, x, y, w in product(
            (Q(1), Q(3, 2), Q(5)),
            (Q(-3), -Q(1, 3), Q(0), Q(2, 3), Q(4)),
            (Q(-1), -Q(1, 3), Q(0), Q(1, 2), Q(1)),
            (Q(-1), -Q(3, 4), Q(0), Q(1, 7), Q(1)),
            (Q(0), Q(1, 15), Q(1, 3), Q(1, 2), Q(1)),
        ):
            h2, s2 = h + w * x**2, s + w * x * y
            forecast = x * s / h
            clipped = min(1, max(-1, forecast))
            change = w * y**2 + s**2 / h - s2**2 / h2
            self.assertEqual(change, h * w * (y - forecast) ** 2 / h2)
            self.assertLessEqual(w * (y - clipped) ** 2 - change, 4 * w * x**2 / h2)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS test_calibration.py")
    unittest.main()
