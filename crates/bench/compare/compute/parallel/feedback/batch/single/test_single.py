"""Small fixed examples for the one-list estimators, without a lab directory."""
# usage: python3 -BS test_single.py

import contextlib
import io
import unittest
from fractions import Fraction as F

import audit
import flat
import flat_limits
import numeric
import overlap
import swap
from estimate import Conditional
from limits import bounds, rare


class Single(unittest.TestCase):
    def test_shared_ticket_covariance(self):
        p = [F(4, 5), F(1, 10), F(1, 10)]
        _, mu = flat.subset_transform(p, F(1, 2), F(1), range(3))
        g = flat.projection(p, mu)
        d = [0, 1, -1]
        actual = flat_limits.vector(g, d)
        self.assertEqual(actual[1] - actual[2], F(68, 1000))
        self.assertGreater(actual[1] - actual[2], F(45, 1000))
        for a in (F(1, 3), F(2, 3), F(1)):
            overlap.check_recursion(F(1, 3), a)
            _, _, edge, degree = overlap.enumerate_coins(6, F(1, 3), a)
            self.assertEqual(degree > edge, a < 1)

    def test_flat_order_and_unequal_scores(self):
        # The missing projection term made this raw variance smaller than the variance after conditioning on the discovery order.
        with contextlib.redirect_stdout(io.StringIO()) as log:
            count, checked, *ratios = flat.compare(
                (1, 31, 1024, 32768), F(1, 50), F(1, 50)
            )
        self.assertIn("failed prediction", log.getvalue())
        self.assertEqual((count, checked), (64, 35))
        self.assertEqual(ratios, sorted(ratios))
        self.assertEqual(flat_limits.binary(F(1, 2), F(1, 1000)), F(3996004, 3006003))

    def test_both_matrix_directions_and_residual(self):
        case = ((F(1, 2),) * 2, F(1, 50), (F(1, 50),) * 2, (F(1, 50), F(51, 100)))
        rows, risk, error = numeric.evaluate(case, io.BytesIO())
        self.assertEqual(rows, 4)
        self.assertTrue(min(risk) > 0)
        self.assertEqual(error, F(49, 16691184))

    def test_ordinary_and_swapped_absorption(self):
        case = (
            (F(1, 2), F(1, 5), F(3, 10)),
            F(1, 4),
            (F(1, 4), F(3, 4), F(1)),
            (F(1), F(1, 4), F(1, 2)),
        )
        orders, _, raw, order, pooled, known, _ = audit.work(*case)
        self.assertEqual(orders, 15)
        self.assertGreater(raw, order)
        self.assertGreater(order, pooled)
        _, same, dense = swap.score(case, compare=True, reverse=True)
        self.assertEqual((same, dense), (pooled, known))

    def test_third_action_violates_the_binary_scale(self):
        s = F(1, 1000)
        case = rare(s, s**4, s**2, s)
        new, old, _ = swap.score(case, compare=True)
        self.assertGreater(bounds(case, old)[0], F(101, 100))
        self.assertLess(bounds(case, new)[1], 1)

    def test_only_paid_slots(self):
        row = Conditional([F(2, 7), F(1, 7)], [1, F(1, 2)], [F(1, 2), F(1, 4)], F(1, 4))
        self.assertLess(row.probability, 1)
        self.assertEqual(numeric.actions(row), ((0, 0), (0, 0)))
        for p in ([], [0], [1, 1]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                Conditional(p, [1] * len(p), [1] * len(p), F(1, 5))


if __name__ == "__main__":
    unittest.main()
