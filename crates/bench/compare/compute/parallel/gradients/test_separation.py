"""Check the separation without any experimental data or random trials."""

import unittest
from fractions import Fraction as F

from separation import certificate

# isort: split
from costfloor import cert


class SeparationTests(unittest.TestCase):
    def test_strict_bounds(self):
        evidence = certificate()
        self.assertLess(evidence["signed_risk_max"], F(318, 100000))
        self.assertGreater(evidence["nonnegative_risk_min"], F(938143, 10**8))
        self.assertLess(evidence["signed_excess_coefficient_max"], F(6962, 10**9))
        self.assertGreater(evidence["simplex_excess_coefficient_min"], F(9269, 10**9))
        self.assertGreater(evidence["balanced_signed_gain_min"], F(86566, 10**12))
        self.assertLess(evidence["balanced_simplex_gain_max"], F(65807, 10**12))

    def test_independent_convex_certificate(self):
        evidence = certificate()
        low, high = 6171993, 45605201
        budget = F(256) * (1 - F(255 * low, 255 * low + high) ** 4)
        self.assertEqual(evidence["budget"], budget)
        weights = (16445005, 17116138) * 128
        lower = cert.lower_bound(weights, (low,) * 256, budget)
        self.assertGreater(lower, evidence["nonnegative_risk_min"])


if __name__ == "__main__":
    unittest.main()
