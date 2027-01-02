"""Check the two one-list integrations on tiny examples without archives or NumPy."""

import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one
import one_check
import raw
import set_check
import set_label
from set_limits import limits, log_range


class OneList(unittest.TestCase):
    def test_arbitrary_order_and_label_specific_repeats(self):
        p = (F(1, 9), F(1, 6), F(2, 9), F(1, 2))
        s = F(1, 4)
        m = (s, F(3, 5), F(1), s)
        x = (F(3, 7), s, F(9, 10), F(1))
        raw, ordered, _, _ = one_check.audit(p, s, m, x)
        contraction, unordered = set_check.verify(p, s, m, x)
        self.assertLess(unordered, ordered)
        self.assertLess(ordered, raw)
        self.assertAlmostEqual(ordered * contraction, unordered)
        a, b = limits(p, s, m, x)
        self.assertLess(b - a, F(1, 10**25))
        self.assertAlmostEqual(unordered, float(a))

    def test_unseen_actions_are_not_needed(self):
        p = (F(1, 8), F(1, 2), F(3, 8))
        m = (F(3, 5), F(2, 3), F(1))
        s = F(1, 5)
        observed = {2: s, 0: F(1)}
        u, _ = one.prepare(p, s, m)
        for order in ((0, 2), (2, 0)):
            self.assertEqual(one.label(p, s, m, observed, order)[1], u[1])
        prob, estimate = set_label.label(p, s, m, observed)
        self.assertEqual(estimate[1], u[1])
        self.assertEqual(set_label.label(p, s, m, {0: F(1), 2: s}), (prob, estimate))

    def test_matching_ray_and_tiny_set_mass(self):
        s = F(1, 3)
        tiny = F(1, 10**12)
        p = (tiny, tiny, 1 - 2 * tiny)
        m = (F(1, 2), F(3, 4), F(7, 8))
        x = tuple(F(2, 3) * z for z in m)
        self.assertEqual(set_check.verify(p, s, m, x), (None, 0))
        observed = dict(enumerate(x))
        prob, estimate = set_label.label(p, s, m, observed)
        self.assertGreater(prob, 0)
        self.assertLess(prob, F(1, 10**21))
        self.assertEqual(estimate, one_check.normalized(p, m))

    def test_five_actions_against_direct_absorption(self):
        p = tuple(F(i, 15) for i in range(1, 6))
        s = F(1, 2)
        m = (F(1), s, s, s, s)
        x = (s, s, F(1), s, F(1))
        contraction, _ = set_check.verify(p, s, m, x)
        self.assertLess(contraction, 1.0)

    def test_binary_rare_limit_needs_order_integration_and_more(self):
        s = F(1, 2)
        eps = F(1, 10**9)
        raw, ordered, binary, _ = one_check.lower(s, eps)
        self.assertGreater(raw, ordered)
        self.assertGreater(ordered, 1)
        self.assertLess(binary, 1)
        self.assertAlmostEqual(ordered / binary, 129 / 128, places=7)
        p = (eps, 1 - eps)
        m = (F(1), s / (1 - eps))
        low, high = limits(p, s, m, (1 - eps, m[1]))
        self.assertLess(high, 1)
        self.assertGreater(low, 1 - F(1, 10**8))
        self.assertEqual(log_range(F(1)), (0, 0))

    def test_unconditioned_and_length_weighted_failures(self):
        peak, _ = raw.certify()
        self.assertLess(peak, F(9, 8))
        self.assertGreater(raw.example(), F(125516, 10**5))
        risk, target = raw.length_counterexample()
        self.assertGreater(risk, target)

    def test_bad_scores_and_orders_are_rejected(self):
        s = F(1, 2)
        p, m = (s, s), (s, F(1))
        for observed in ({}, {0: s / 2}, {0: 2}, {2: s}, {-1: s}):
            with self.assertRaises(ValueError):
                set_label.label(p, s, m, observed)
        with self.assertRaises(ValueError):
            one.label(p, s, m, {0: s}, (0, 0))
        with self.assertRaises(ValueError):
            one.binary(p, s, m, {1: 2})


if __name__ == "__main__":
    unittest.main()
