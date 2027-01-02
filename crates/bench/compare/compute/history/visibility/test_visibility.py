# usage: python3 -BS test_visibility.py
"""Independent checks of the forecast law, alternatives, and calibration costs."""

import sys
import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, pairwise, product
from math import prod

from ceiling import coordinate, law
from moments import fit, fitted, triples
from visibility import (
    HIDDEN,
    LAST,
    LINEAR,
    PAIR,
    POINTS,
    SIGNS,
    ambiguity,
    forecasts,
    one_bit,
    overlap,
    population,
    remaining,
)


def hidden_paths(n, rho, r):
    """Sum the explicit hidden paths without using the filter."""
    mass = defaultdict(Q)
    signal = defaultdict(Q)
    for hidden in product(SIGNS, repeat=n + 1):
        prior = Q(1, 2) * prod((1 + rho * x * y) / 2 for x, y in pairwise(hidden))
        for path in product(SIGNS, repeat=n):
            prob = prior * prod((1 + r * x * y) / 2 for x, y in zip(hidden, path))
            mass[path] += prob
            signal[path] += prob * hidden[-1] * r
    return {h: (p, signal[h] / p) for h, p in mass.items() if p}


def moment(rows, indices):
    return sum(p * prod(h[i] for i in indices) for h, (p, _) in rows.items())


class Visibility(unittest.TestCase):
    def test_terminal_value(self):
        p = Q(17, 23)
        for bid in (Q(0), Q(1, 4), p, Q(5, 6), Q(1)):
            achieved = p * bid + (1 - bid**2) / 2
            optimal = (1 + p**2) / 2
            self.assertEqual(optimal - achieved, ((2 * p - 1) - (2 * bid - 1)) ** 2 / 8)

    def test_full_episode_on_prior_tasks(self):
        # Independent Bellman recursion on the posterior of the changed law.
        x = Q(11, 16)
        for task in ("recovery", "throughput", "buffer"):

            def optimum(t, s, prior, task=task):
                scores = []
                for a in range(3):
                    p, lo, hi = law(task, x, t, s, a)
                    changed = Q(1, 10) + Q(4, 5) * p
                    mean = (1 - prior) * p + prior * changed
                    value = (lo + (hi - lo) * mean) / 100
                    if t < 2:
                        value += Q(19, 20) * (
                            mean * optimum(t + 1, 1, prior * changed / mean)
                            + (1 - mean)
                            * optimum(t + 1, 0, prior * (1 - changed) / (1 - mean))
                        )
                    scores.append(value)
                return max(scores)

            average = sum(optimum(0, s, Q(1, 2)) for s in (0, 1)) / 2
            row = coordinate(task, x)
            self.assertEqual(average, row["full"])
            self.assertEqual(row["bit"], row["full"])
            self.assertEqual(row["common"] < average, task == "throughput")

    def test_explicit_sign_paths(self):
        rho, r = POINTS["Middle"]
        rows = population(5, rho, r**2)
        self.assertEqual(
            hidden_paths(5, rho, r), {h: (p, a[HIDDEN]) for h, (p, a) in rows.items()}
        )
        for size, role in ((1, LAST), (2, PAIR)):
            conditional = defaultdict(Q)
            for h, (p, values) in rows.items():
                conditional[h[-size:]] += p * (values[HIDDEN] - values[role])
            self.assertTrue(all(value == 0 for value in conditional.values()))

    def test_linear_optimum_and_alias(self):
        for rho, r in (POINTS["Strong"], POINTS["Fast"]):
            h = population(6, rho, r**2)
            l = population(6, rho, r**2, LINEAR)
            for size in (0, 1, 2, 3):
                for indices in combinations(range(6), size):
                    self.assertEqual(moment(h, indices), moment(l, indices))
            for index in range(6):
                self.assertEqual(
                    sum(
                        p * path[index] * (v[HIDDEN] - v[LINEAR])
                        for path, (p, v) in h.items()
                    ),
                    0,
                )
            for _, values in l.values():
                self.assertLessEqual(abs(values[LINEAR]), rho)

    def test_first_identifying_information(self):
        for rho, r in POINTS.values():
            a, b = rho * r**2, rho**2 * r**2
            hidden = population(4, rho, r**2)
            self.assertEqual(moment(hidden, range(4)), a**2)
            for alt in (PAIR, LINEAR):
                self.assertEqual(
                    population(3, rho, r**2), population(3, rho, r**2, alt)
                )
                other = population(4, rho, r**2, alt)
                tv, affinity = overlap(rho, r**2, alt)
                diff = moment(other, range(4)) - a**2
                if alt == LINEAR:
                    self.assertEqual(diff, 2 * (b - a * a) ** 2 / (1 + b - 2 * a * a))
                    self.assertEqual(tv, diff / 2)
                else:
                    lag = moment(hidden, (0, 3)) - moment(other, (0, 3))
                    self.assertEqual(diff, a * lag)
                    self.assertEqual(
                        lag, (b - a * a) ** 2 / (a * (1 - a * a)) if a else 0
                    )
                    self.assertEqual(tv, lag / 2)
                self.assertLessEqual(remaining(affinity, 1), 1 - tv)
                self.assertLessEqual(remaining(affinity, 192), remaining(affinity, 48))

    def test_one_bit_and_mixture(self):
        rho, r = POINTS["Middle"]
        rows = population(3, rho, r**2)
        risks = []
        for assign in product((0, 1), repeat=8):
            moments = [[0, 0, 0], [0, 0, 0]]
            for (p, v), group in zip(rows.values(), assign, strict=True):
                moments[group][0] += p
                moments[group][1] += p * v[HIDDEN]
                moments[group][2] += p * v[HIDDEN] ** 2
            risks.append(sum(c - b * b / a for a, b, c in moments if a) / 8)
        self.assertEqual(min(risks), one_bit(rows))
        for alt in (PAIR, LINEAR):
            left, right, both = ambiguity(5, rho, r**2, alt)
            self.assertGreater(both, 0)
            self.assertLessEqual(both, min(left, right) / 2)
            loss = Q(0)
            h = population(5, rho, r**2)
            other = population(5, rho, r**2, alt)
            for path, (p, v) in h.items():
                q = other[path][0]
                center = (p * v[HIDDEN] + q * v[alt]) / (p + q)
                loss += (
                    p * (center - v[HIDDEN]) ** 2 + q * (center - v[alt]) ** 2
                ) / 16
            self.assertEqual(both, loss)

    def test_finite_calibration(self):
        rho, r = POINTS["Middle"]
        raw = hidden_paths(3, rho, r)
        reference = defaultdict(Q)
        for (a, (p, _)), (b, (q, _)) in product(raw.items(), repeat=2):
            terms = [(x[0] * x[1] + x[1] * x[2]) // 2 for x in (a, b)]
            reference[fit(terms.count(1), terms.count(-1), 2, Q)] += p * q
        self.assertEqual(reference, triples(2, rho, r**2, Q))
        small = triples(4, rho, r**2, Q)
        exact = fitted(small, rho, r**2, Q)
        decimal = fitted(triples(4, rho, r**2), rho, r**2)
        for x, y in zip(exact, decimal, strict=True):
            self.assertAlmostEqual(float(x), y, places=14)
        for params in small:
            for block in forecasts(5, *params):
                self.assertTrue(all(-1 <= x <= 1 for row in block for x in row))

    def test_opposite_orders(self):
        rho, r = POINTS["Middle"]
        rows = population(5, rho, r**2)
        a = (-1, -1, -1, -1, 1)
        b = (1, -1, -1, 1, -1)
        c = (1, -1, 1, 1, -1)
        d = (-1, -1, 1, -1, 1)
        self.assertEqual(
            tuple(x + y for x, y in zip(a, c)), tuple(x + y for x, y in zip(b, d))
        )
        self.assertGreater(rows[a][1][HIDDEN], rows[b][1][HIDDEN])
        self.assertGreater(rows[c][1][HIDDEN], rows[d][1][HIDDEN])

    def test_no_information_and_perfect_feedback(self):
        for rho, r in ((Q(0), Q(3, 4)), (Q(3, 4), Q(0)), (Q(3, 4), Q(1))):
            rows = population(5, rho, r * r)
            self.assertTrue(all(len(set(v)) == 1 for _, v in rows.values()))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS test_visibility.py")
    unittest.main()
