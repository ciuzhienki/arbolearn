"""Exact checks on small menus."""
# usage: python3 -BS test_oracle.py

import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
import independent
import oracle
import sharp


class Exact(unittest.TestCase):
    def test_conditional_estimate_and_no_noise_at_agreement(self):
        for p, s, x, student in oracle.cases():
            if len(p) > 3:
                continue
            with self.subTest(p=p, s=s, student=student):
                total, worst, risk = oracle.verify(p, s, x, student, 4)
                pi = oracle.normalize([q * y for q, y in zip(p, x, strict=True)])
                self.assertGreater(total, 0)
                self.assertLessEqual(worst, 1 - s)
                if student == pi:
                    self.assertEqual(risk, 0)

    def test_averaging_arbitrarily_coupled_roles(self):
        for n, limit in ((2, 4), (3, 4)):
            for law in sharp.laws(n, limit):
                self.assertLessEqual(sharp.verify(n, law), 4.0)
        for k in (2, 3, 4, 1024):
            self.assertGreater(sharp.lower(k), 3.999999)

    def test_pair_projection_and_unbiasedness(self):
        for args in oracle.cases():
            with self.subTest(case=args):
                independent.check_risk(*args)

    def test_joint_acceptance_and_feature_variance(self):
        p = oracle.normalize((13, 5, 2))
        s, v, hi = F(1, 4), F(2, 3), F(1)
        m = (v, s, hi)
        for x in (m, (hi, v, s), (s, s, s), (hi, hi, hi)):
            features.verify(p, s, m, x, absorb=True)

    def test_arbitrary_coupling_breaks_the_feature_bound(self):
        self.assertGreater(features.counterexample(), 4)

    def test_pair_separation(self):
        a, b = 16_445_005, 17_116_138
        ceiling = F(199967, 10**9)
        self.assertGreater(4 * a * b, ((1 - ceiling) * (a + b)) ** 2)
        self.assertGreater(F(93814339, 10**10), ceiling * F(469, 10))

    def test_single_list_reuse_is_not_independent(self):
        p = (F(1, 2),) * 2
        s = F(1, 2)
        x = (s, F(1))
        # A single ticket sampled as both draws gives zero correction.
        # Even integrating them separately on one order is biased.
        mean = 0
        for order, prob in oracle.orders(p, s):
            label, _ = independent.pair_labels(p, s, x, (s, s), [order, order])
            mean += prob * label[0]
        self.assertNotEqual(mean, F(1, 3))

    def test_per_item_clipping_alone_exceeds_the_negative_budget(self):
        p = oracle.normalize((1, 1, 1, 97))
        s = F(1, 4)
        x = (F(1), s, s, F(1))
        for debit in (False, True):
            label = oracle.correction(p, s, x, (F(1),) * 4, {0}, (1, 2), debit=debit)
            cost = sum(max(-y, 0) for y in label)
            self.assertEqual(sum(label), 1)
            self.assertEqual(cost <= 1 - s, debit)

    def test_wrong_student_does_not_justify_clipping_outputs(self):
        p = oracle.normalize((1, 9))
        s = F(1, 4)
        x = (s, F(1))
        label = oracle.correction(p, s, x, (F(1), F(1)), {1}, (0,))
        # The terminal discovery alone gives -191/1600. Integrate the alternative continuation to the full base with mass q * (1-s).
        terminal = F(-191, 1600)
        expected = terminal + F(13, 40) * (1 - s) * (F(1, 37) - p[0])
        self.assertEqual(label[0], expected)
        self.assertLess(label[0], 0)
        self.assertEqual(sum(label), 1)


if __name__ == "__main__":
    unittest.main()
