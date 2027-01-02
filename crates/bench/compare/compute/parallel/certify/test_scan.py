"""Small exact witnesses. No forecast labels or training data."""

import unittest
from fractions import Fraction as F
from itertools import product

from scan import Row, audit, point

HALF = F(1, 2)
ZERO = Row(HALF, 1, HALF, (0, 0), (0, 0))


class Check(unittest.TestCase):
    def inside(self, x, bounds):
        self.assertLessEqual(bounds[0], x)
        self.assertLessEqual(x, bounds[1])

    def test_local_formula_by_squaring(self):
        # Direct raw payoff from the independent binary posterior discriminant.
        for a, x, g in product(
            (HALF, F(1, 32)), (0, F(1, 8), HALF, 1), (-3, 0, F(1, 4), 2)
        ):
            row = Row(a, 1, x, (0, g), (0, 0))
            z = audit([[row, row]])[0][0]
            lo, hi = z.recursive
            lower = 2 * lo - g + 1
            upper = 2 * hi - g + 1
            discriminant = (g - 1) ** 2 + 4 * a * g
            self.assertLessEqual(max(0, lower) ** 2, discriminant)
            self.assertGreaterEqual(upper, 0)
            self.assertLessEqual(discriminant, upper**2)
            self.assertEqual(z.executed, x * g)
            self.assertEqual(z.optimal_loss, point(max(g, 0) - x * g))

    def test_negative_slope_at_odd_boundary(self):
        rows = [
            [ZERO._replace(next=point(F(3, 4))), ZERO._replace(next=point(F(1, 4)))]
        ] * 5
        for w in (1, 2, 3, 5, 8):
            for i, pair in enumerate(audit(rows, terminal=(-1, 1), width=w)):
                v = (-HALF) ** (5 - i)
                self.assertEqual([p.executed for p in pair], [-v, v])
                self.assertEqual([p.recursive for p in pair], [point(-v), point(v)])

    def test_exact_policy_can_lose_to_unpenalized_control(self):
        first = Row(F(7, 16), F(1, 8), F(1, 4), (0, 0), (0, 1))
        second = Row(F(3, 8), HALF, F(3, 4), (0, 1), (0, 0))
        rows = [[first, first], [ZERO._replace(reward=point(F(7, 8))), second]]
        result = audit(rows, tolerance=0)
        self.assertTrue(all(r.probability for pair in result for r in pair))
        root = result[0][0]
        self.assertEqual(root.executed, F(27, 32))
        self.assertEqual(root.recursive, point(root.executed))
        self.assertEqual(root.gap, point(-F(1, 8)))
        self.assertEqual(root.greedy, 0)
        # The hard optimum chooses action one, then one. It earns one.
        self.inside(F(5, 32), root.optimal_loss)
        self.assertGreater(root.optimal_loss[0], 0)

    def test_three_layers_with_wrong_actions(self):
        # Exact posterior masses are (3/4, 1/4) at every time, irrespective of deployment.
        l = Row(F(3, 8), HALF, 0, (0, 1), (F(3, 4), F(1, 4)))
        r = Row(F(5, 8), HALF, 1, (1, 0), (F(1, 4), F(3, 4)))
        rows = [
            [
                l._replace(reward=(-F(3, 8), -F(1, 8))),
                r._replace(reward=(-F(1, 8), -F(3, 8))),
            ],
            [l._replace(x=HALF), r._replace(x=HALF, reward=(-HALF, -F(3, 2)))],
            [l, r],
        ]
        for w in (1, 2, 3):
            j = v = best = (0, 0)
            for pair, result in reversed(
                list(zip(rows, audit(rows, width=w), strict=True))
            ):
                nxt = []
                for row, z, y in zip(pair, result, (F(3, 4), F(1, 4)), strict=True):

                    def qs(vals, row=row):
                        return [
                            u + (1 - p) * vals[0] + p * vals[1]
                            for u, p in zip(row.reward, row.next, strict=True)
                        ]

                    a, b = qs(v)
                    self.assertEqual((b - a) * y * (1 - y), row.price * (y - row.prior))
                    self.inside(b - a, z.gap)
                    raw = (1 - y) * a + y * b
                    self.inside(raw, z.recursive)
                    if z.greedy is not None:
                        self.assertEqual(z.greedy, int(b > a))
                    if z.probability:
                        self.assertLessEqual(abs(row.x - y), F(1, 100000))
                    c, d = qs(j)
                    run = (1 - row.x) * c + row.x * d
                    optimum = max(qs(best))
                    self.assertEqual(z.executed, run)
                    self.inside(optimum - run, z.optimal_loss)
                    nxt.append((run, raw, optimum))
                j, v, best = zip(*nxt, strict=True)

    def test_realized_excess_can_have_either_sign(self):
        for x in (0, 1):
            r = ZERO._replace(x=x, reward=(0, F(3, 2)))
            z = audit([[r, r]])[0][0]
            self.assertFalse(z.probability)
            if x:
                self.assertGreater(z.executed, z.recursive[1])
            else:
                self.assertLess(z.executed, z.recursive[0])

    def test_naive_intervals_can_explode(self):
        earlier = ZERO._replace(next=(F(1, 4), F(3, 4)))
        final = ZERO._replace(x=0)
        rows = [[earlier] * 2] * 8 + [[final] * 2]
        for w in (1, 3, 4):
            for pair in audit(rows, width=w):
                self.assertTrue(
                    all(p.recursive == point(0) and p.executed == 0 for p in pair)
                )
        # If each coefficient may independently become 3/4, the constant error 1/2 would get inflated at each earlier step.
        self.assertGreater(HALF * F(3, 2) ** 8, 12)

    def test_grouping_loses_correlations(self):
        # W-J at C and B pays (0,1), and B flips states. Every action at A earns exactly one across B,C.
        stay = ZERO._replace(x=0)
        one = stay._replace(reward=(0, 1))
        a = stay._replace(next=(0, 1))
        b = [stay._replace(next=(1, 1)), one]
        c = [stay, one]
        rows = [[stay, stay], [stay, stay], [a, a], b, c]
        self.assertEqual(audit(rows, width=5)[0][0].optimal_loss, (1, 1))
        self.assertEqual(audit(rows, width=2)[0][0].optimal_loss, (0, 2))

    def test_invalid_prior(self):
        for p in (0, 1):
            with self.assertRaises(ValueError):
                audit([[ZERO._replace(prior=p), ZERO]])


if __name__ == "__main__":
    unittest.main()
