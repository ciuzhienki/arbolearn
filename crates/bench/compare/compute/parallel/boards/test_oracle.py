"""Deterministic checks that need no positions, network, or project imports."""

import unittest
from collections import defaultdict
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

from oracle import SCALE, UNIT, _nearest, check, factor


def exact_sets(prior, a, b, k):
    """Close the paid-set recursion by summing the self-loop at each subset."""
    n = len(prior)
    total = sum(prior)

    @cache
    def visit(mask):
        accum = defaultdict(F)
        normalizer = 0
        for i, x in enumerate(prior):
            union = mask | (1 << i)
            accum[union] += x * a
            normalizer += x * a
            if union != mask:
                normalizer += x * (b - a)
                for new, prob in visit(union).items():
                    accum[new] += x * (b - a) * prob
        assert sum(accum.values()) == normalizer
        return {new: v / normalizer for new, v in accum.items()}

    dist = {0: F(1)}
    for _ in range(k):
        following = defaultdict(F)
        for m, x in dist.items():
            for t, y in visit(0).items():
                following[m | t] += x * y
        dist = following
    assert sum(dist.values()) == 1 and n <= 4 and total > 0
    return dist


def direct_variance(prior, factors, lo, hi, k):
    """Condition on the first step, then sum all squared continuation factors."""
    w = [a * b for a, b in zip(prior, factors, strict=True)]
    law = [F(v, sum(w)) for v in w]
    innovation = retention = F()
    for i, p in enumerate(prior):
        distance = sum((int(i == j) - x) ** 2 for j, x in enumerate(law))
        t = F(factors[i] - lo, hi - lo)
        innovation += p * (lo + (hi - lo) * t * t) * distance
        retention += p * (hi - lo) * (1 - t) ** 2
    return innovation / (hi * sum(prior) - retention) / k


class Audit(unittest.TestCase):
    def test_rounding(self):
        self.assertEqual([_nearest(i, 2) for i in (1, 3, 5, 7)], [0, 2, 2, 4])
        with localcontext() as ctx:
            ctx.prec = 100
            for beta, q in product(
                (1, 4), (-SCALE, -123456789, -1, 0, 1, 123456789, SCALE)
            ):
                x = UNIT * (Decimal(beta * q) / SCALE).exp()
                self.assertEqual(
                    factor(q, beta), x.to_integral_value(rounding=ROUND_HALF_EVEN)
                )
        self.assertEqual(check([3], [SCALE], 1, 4)["scores"], (136815603,))
        self.assertEqual(round(3 * UNIT * Decimal(1).exp()), 136815604)

    def test_small_menus(self):
        prior = (7, 4, 1)
        q = (-SCALE, 130000001, SCALE)
        for beta, k in product((1, 4), repeat=2):
            r = check(prior, q, beta, k)
            dist = exact_sets(prior, r["lo"], r["hi"], k)
            b = sum(s.bit_count() * v for s, v in dist.items())
            self.assertEqual(r["queries"], b)
            for i, u in enumerate(r["inclusion"]):
                self.assertEqual(
                    u, float(sum(x for s, x in dist.items() if s >> i & 1))
                )
            self.assertEqual(
                r["teacher_mse"],
                float(direct_variance(prior, r["factors"], r["lo"], r["hi"], k)),
            )
            law = [F(x, sum(prior)) for x in prior]
            costs = []
            for h in range(len(prior) + 1):
                costs.append(
                    sum(
                        prod(law[i] for i in t) * len(set(t) | set(range(h)))
                        for t in product(range(len(prior)), repeat=k)
                    )
                )
            h = max(i for i, c in enumerate(costs) if c <= b)
            self.assertEqual((r["h"], r["head_cost"]), (h, costs[h]))
            weights = r["scores"]
            actual = sum(law[:h]) * sum(
                F(weights[i] * q[i], sum(weights[:h])) for i in range(h)
            )
            actual -= sum(law[i] * q[i] for i in range(h))
            self.assertEqual(r["head_q_gain"], float(actual / SCALE))

    def test_float_budget_failure(self):
        p = (71667872, 21745021, 21745021)
        r = check(p, [SCALE, -SCALE, 0], 1, 1)
        b = sum(
            s.bit_count() * v for s, v in exact_sets(p, r["lo"], r["hi"], 1).items()
        )
        price = 2 + F(p[-1], sum(p))
        self.assertLess(b, price)
        self.assertEqual(float(b), float(price))
        self.assertEqual(r["h"], 1)
        self.assertEqual(r["head_q_gain"], 0.0)

    def test_flat_last_and_bounds(self):
        for q in ((0, 0, 0), (-SCALE, -SCALE, SCALE)):
            r = check((1, 1, 1), q, 4, 4)
            self.assertEqual(r["h"], 2)
            self.assertEqual(r["head_q_gain"], 0.0)
            self.assertTrue(r["simplex_certified"])
            if q[2]:
                self.assertEqual(r["teacher_mse"], r["sample_mse"])
                self.assertEqual(
                    r["target_half_win_gain"],
                    float(F(r["hi"], r["hi"] + 2 * r["lo"]) - F(1, 3)),
                )
            else:
                self.assertEqual(r["support_floor"], r["inclusion_floor"])
                self.assertEqual(r["best_label_only_mse"], 0.0)
        tiny = check((1, 1), (0, 1), 1, 1)
        self.assertEqual(tiny["target_lift"], 0.0)
        self.assertEqual(tiny["target_q_gain"], 0.0)

    def test_simplex_and_losses(self):
        r = check((2, 1, 1), (0, SCALE, -SCALE), 1, 1)
        b = r["queries"] / 3
        p = [F(1, 2), F(1, 4), F(1, 4)]
        target = [F(x, sum(r["scores"])) for x in r["scores"]]
        corrected = [x + (y - x) / b for x, y in zip(p, target, strict=True)]
        self.assertEqual(r["simplex_ok"], min(corrected) >= 0)
        err = sum((x - y) ** 2 for x, y in zip(p, target, strict=True))
        dense_error = sum((x - y) ** 2 for x, y in zip(corrected, target, strict=True))
        self.assertAlmostEqual(r["mixed_mse"], float((1 - b) * err))
        self.assertAlmostEqual(
            r["corrected_mse"], float((1 - b) * err + b * dense_error)
        )

    def test_invalid(self):
        for args in (
            ([], [], 1, 1),
            ([1], [False], 1, 1),
            ([1], [0], True, 1),
            ([1], [0], 1, True),
            ([0], [0], 1, 4),
            ([1], [SCALE + 1], 1, 4),
        ):
            with self.assertRaises(ValueError):
                check(*args)


if __name__ == "__main__":
    unittest.main()
