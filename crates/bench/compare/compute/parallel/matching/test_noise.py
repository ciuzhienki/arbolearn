"""Exact finite checks for the noise lower bound and the role of a center."""

import unittest
from fractions import Fraction as F

from noise import (
    Atom,
    coefficients,
    contrast,
    draws,
    moments,
    pair_factors,
    rates,
    study,
)
from theory import Record, all_scores, paired


def erasure(offset=1, variance=1):
    half = F(1, 2)
    return (
        Atom(half, 0, offset + 1, variance),
        Atom(half, half, offset, variance),
        Atom(0, half, offset - 1, variance),
    )


def binary(distance):
    high, low = (1 + distance) / 2, (1 - distance) / 2
    return Atom(high, low, 1, 1), Atom(low, high, 0, 1)


ASYMMETRIC = (
    Atom(F(1, 2), F(1, 6), 1, 0),
    Atom(F(1, 4), F(2, 3), 0, 4),
    Atom(F(1, 4), F(1, 6), 3, 1),
)


class TestNoise(unittest.TestCase):
    def test_basis_against_assignment_oracles(self):
        r = moments(ASYMMETRIC).r
        for sample, _ in draws(ASYMMETRIC, 2):
            weights = coefficients(sample, r)
            for i in range(4):
                rows = tuple(
                    Record(x.a, x.b, int(i == j), int(i == j))
                    for j, x in enumerate(sample)
                )
                for name, method in (("All", all_scores), ("Pair", paired)):
                    a, b = method(rows)
                    self.assertEqual(weights[name][i], a - b)

    def test_conditional_coefficients(self):
        # A uniformly chosen slot after the shuffle. Test every singleton.
        for law in (ASYMMETRIC, erasure()):
            r = moments(law).r
            for atom in law:
                totals = {}
                for sample, probability in draws(law, 2):
                    for name, weights in coefficients(sample, r).items():
                        load = sum(w for x, w in zip(sample, weights) if x == atom)
                        totals[name] = totals.get(name, 0) + load * probability
                for name in ("Direct", "Pair", "All", "Balance", "Covariance"):
                    self.assertEqual(totals[name], atom.a - atom.b)

    def test_homogeneous_noise_and_tight_bound(self):
        for gap in (F(0), F(1), F(1, 5), F(1, 100)):
            law = binary(gap)
            factor, remainder = pair_factors(law)
            self.assertEqual(factor, 2 * gap**2 / (1 + gap**2))
            self.assertEqual(factor + remainder, 2 * gap**2)
        for law in (binary(F(0)), binary(F(1)), binary(F(1, 5)), erasure()):
            x = study(law, 2)
            r = moments(law).r
            self.assertEqual(x["Balance"].noise, r)
            self.assertEqual(x["Pair"].noise, pair_factors(law)[0])
            self.assertEqual(x["Covariance"].noise, 4 * r / (3 + r))
            self.assertLessEqual(x["Balance"].noise, x["Covariance"].noise)
            self.assertLessEqual(x["Covariance"].noise, x["All"].noise)
            self.assertLessEqual(x["All"].noise, x["Pair"].noise)
            self.assertLessEqual(x["Pair"].noise, 2 * r)

    def test_noise_only_on_the_shared_outcome(self):
        a, b, c = erasure(variance=0)
        x = study((a, b._replace(variance=1), c), 1)
        self.assertEqual(x["Balance"].noise, 0)
        self.assertEqual(x["All"].noise, F(1, 2))
        self.assertEqual(x["Pair"].noise, F(1, 2))

    def test_center_projection_and_optimum(self):
        p = moments(ASYMMETRIC)
        self.assertNotEqual(p.optimal, p.overlap)
        optimal = study(ASYMMETRIC, 2, p.optimal)["Balance"].total
        projected = study(ASYMMETRIC, 2, p.overlap)
        for center in (0, 1, p.overlap):
            x = study(ASYMMETRIC, 2, center)["Balance"]
            excess = p.r * (1 - p.r) * (center - p.optimal) ** 2
            self.assertEqual(x.total, optimal + excess)
        for name in ("Direct", "Pair", "All"):
            x = projected[name]
            self.assertEqual(x.bias, 0)
            self.assertEqual(x.total, projected["Balance"].total + x.residual)

    def test_exact_thresholds(self):
        for variance in (0, 1, F(36, 25), 2):
            x = study(erasure(variance=variance), 2)
            self.assertEqual(x["All"].total, F(1, 4) + variance * F(31, 48))
            self.assertEqual(x["Pair"].total, F(1, 4) + variance * F(3, 4))
            self.assertEqual(x["Direct"].total, F(1, 4) + variance)
            self.assertEqual(x["Balance"].total, F(1, 2) + variance * F(1, 2))
            self.assertEqual(x["Covariance"].total, F(5, 14) + variance * F(4, 7))

    def test_cost_and_normalization(self):
        law, cost = erasure(), F(6, 5)
        r = moments(law).r
        adjusted = labeled = plug = F(0)
        for sample, probability in draws(law, 2):
            weights = coefficients(sample, r)
            y = tuple(z.mean for z in sample)
            net = (y[0] - cost, y[1] - cost, *y[2:])
            s = sum(z.delta**2 for z in sample) / 4
            adjusted += probability * (
                (3 + r) * contrast(weights["Covariance"], y) - (3 + s) * cost
            )
            labeled += probability * contrast(weights["Covariance"], net)
            plug += probability * contrast(weights["Sample"], y)
        self.assertEqual(adjusted, (3 + r) * (1 - cost))
        self.assertEqual(labeled, 1 - cost * (4 * r) / (3 + r))
        self.assertGreater(labeled, 0)
        self.assertEqual(plug - 1, F(-391, 10920))

    def test_shared_records_supply_a_center(self):
        for m in (1, 2):
            for sample, _ in draws(erasure(), m):
                w = coefficients(sample, F(1, 2))
                self.assertEqual(w["All"], w["Overlap"])
        # At constant nonzero contrast magnitude the same center is the mean.
        r = F(1, 25)
        x = study(binary(F(1, 5)), 2)
        self.assertEqual(x["Overlap"].bias, -(1 - r) / 4 * F(1, 5))

    def test_stratification_if_the_sampler_permits_it(self):
        positive, neutral, negative = erasure()
        sample = positive, neutral, neutral, negative
        scores = coefficients(sample, F(1, 2))["Direct"]
        gap = contrast(scores, (x.mean for x in sample))
        self.assertEqual(gap, 1)
        self.assertGreater(gap - sum(map(abs, scores)) / 25, F(47, 100))

    def test_choice_after_a_fixed_cost(self):
        amplitude = F(1, 25)
        hits = rates(erasure(variance=amplitude**2), 2, F(47, 100), amplitude)
        expected = {
            "All": 59,
            "Pair": 56,
            "Direct": 55,
            "Balance": 48,
            "Oracle": 60,
            "Overlap": 59,
            "Row": 44,
            "Covariance": 44,
            "Sample": 51,
        }
        self.assertEqual(hits, {k: F(v, 64) for k, v in expected.items()})


if __name__ == "__main__":
    unittest.main()
