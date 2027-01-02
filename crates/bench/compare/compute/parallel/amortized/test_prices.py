"""Small exact cases. These inputs are excluded from all proposed study panels."""

import unittest
from itertools import product

from prices import UNIT, Plan, dual, features, fit, infer, search, suffix


def unit(rewards, slots):
    return Plan((slots,), tuple(((0, (0,)), (x, (1,))) for x in rewards))


def feasible(plan):
    choices = [range(len(row)) for row in plan.stages]
    for path in product(*choices):
        options = [row[a] for row, a in zip(plan.stages, path, strict=True)]
        if all(sum(c[j] for _, c in options) <= b for j, b in enumerate(plan.capacity)):
            yield path, sum(r for r, _ in options)


class Prices(unittest.TestCase):
    def test_all_prefixes(self):
        stages = (
            ((0, (0, 0)), (6, (3, 2)), (4, (0, 1))),
            ((5, (2, 1)), (0, (0, 0)), (5, (1, 2))),
            ((4, (2, 1)), (6, (3, 2)), (0, (0, 0))),
        )
        for capacity in product(range(5), repeat=2):
            plan = Plan(capacity, stages)
            paths = dict(feasible(plan))
            best = min(paths, key=lambda a: (-paths[a], a))
            optimum = paths[best]
            count = search(plan, (0, 0)).entered
            raw = [search(plan, (0, 0), k) for k in range(count + 1)]
            for price in (
                (0, 0),
                (1, 257),
                (640, 384),
                (512, 0),
                (0, 3000),
                (10**30, 10**30),
            ):
                remaining = suffix(plan, price)
                for path, value in paths.items():
                    left = list(capacity)
                    gain = 0
                    for t in range(len(path) + 1):
                        budget = sum(p * b for p, b in zip(price, left, strict=True))
                        self.assertGreaterEqual(
                            gain + (budget + remaining[t]) // UNIT, value
                        )
                        if t < len(path):
                            r, c = stages[t][path[t]]
                            gain += r
                            left = [b - x for b, x in zip(left, c, strict=True)]
                whole = search(plan, price)
                self.assertLessEqual(whole.entered, count)
                self.assertEqual(
                    (whole.actions, whole.reward, whole.pending), (best, optimum, 0)
                )
                previous = None
                for k, control in enumerate(raw):
                    stop = search(plan, price, k)
                    self.assertEqual(stop.entered, min(k, whole.entered))
                    self.assertEqual(stop.reward, paths[stop.actions])
                    self.assertLessEqual(stop.reward, optimum)
                    self.assertGreaterEqual(stop.upper, optimum)
                    self.assertGreaterEqual(stop.reward, control.reward)
                    self.assertLessEqual(stop.upper, control.upper)
                    if previous:
                        self.assertGreaterEqual(stop.reward, previous.reward)
                        self.assertLessEqual(stop.upper, previous.upper)
                    previous = stop

    def test_zero_gap_can_leave_a_tie(self):
        plan = unit((1, 1), 1)
        partial = search(plan, (UNIT,), 0)
        self.assertEqual(partial.reward, partial.upper)
        self.assertEqual(partial.actions, (1, 0))
        self.assertGreater(partial.pending, 0)
        self.assertEqual(search(plan, (UNIT,)).actions, (0, 1))

    def test_unit_cost_mechanism(self):
        # The only training input reverses the order of this same multiset.
        coef = fit([unit(range(3, 11), 2)])
        plan = unit(range(10, 2, -1), 2)
        x = features(plan)
        prices = [(0,), infer(x, (4, 0, 0)), infer(x, coef)]
        self.assertEqual(prices, [(0,), (1248,), (2184,)])
        self.assertEqual([search(plan, p).entered for p in prices], [77, 20, 11])
        self.assertEqual(dual(plan, prices[2]), 19 * UNIT)
        self.assertEqual([dual(plan, p) // UNIT for p in prices], [52, 25, 19])

    def test_resource_order_and_loose_constraints(self):
        stages = (
            ((9, (2, 1, 0)), (0, (0, 0, 0))),
            ((0, (0, 0, 0)), (3, (0, 3, 0))),
        )
        plan = Plan((1, 3, 8), stages)
        swap = Plan(
            plan.capacity[::-1],
            tuple(tuple((r, c[::-1]) for r, c in row) for row in stages),
        )
        self.assertEqual(features(plan)[::-1], features(swap))
        self.assertEqual(infer(features(plan), (4, 0, 0)), (768, 192, 0))
        for coef in ((4, 0, 0), (1, 8, 7)):
            prices = infer(features(plan), coef)
            self.assertEqual(search(plan, prices), search(swap, prices[::-1]))

    def test_tighter_root_can_cost_more(self):
        plan = unit((1, 1, 1, 1, 2), 2)
        p, q = (UNIT,), (2 * UNIT,)
        self.assertEqual((dual(plan, p), dual(plan, q)), (3 * UNIT, 4 * UNIT))
        self.assertEqual((search(plan, p).entered, search(plan, q).entered), (39, 35))

    def test_invisible_reward_distribution(self):
        left = unit((12, 11, 10, 0), 2)
        right = unit((19, 5, 5, 4), 2)
        self.assertEqual(features(left), features(right))
        for price in range(12 * UNIT + 1):
            a = dual(left, (price,)) - 23 * UNIT
            b = dual(right, (price,)) - 24 * UNIT
            self.assertGreaterEqual(max(a, b), 5 * UNIT // 2)

    def test_prices_and_boundaries(self):
        empty = Plan((0,), ())
        self.assertEqual(features(empty), ((0, 0, 0),))
        self.assertEqual(search(empty, (1,)).reward, 0)
        for bad in ((-1,), (1.5,), (0, 1), (), (True,)):
            with self.assertRaises(ValueError):
                search(empty, bad)
        with self.assertRaises(ValueError):
            search(empty, (0,), -1)
        with self.assertRaises(ValueError):
            Plan((1,), (((1, (1,)),),))
        with self.assertRaises(ValueError):
            Plan((1,), (((0, (0,)), (4, (-1,))),))
        with self.assertRaises(ValueError):
            fit([])

    def test_half_ticks_flat_loss_and_three_resources(self):
        from fractions import Fraction

        self.assertEqual(
            infer(((Fraction(2), 0, 0), (Fraction(6), 0, 0)), (1, 0, 0)), (0, 2)
        )
        empty = Plan((0, 1, 2), (((0, (0, 0, 0)),),))
        self.assertEqual(fit([empty]), (0, 0, 0))
        plan = Plan(
            (2, 1, 2),
            (
                ((4, (2, 0, 0)), (0, (0, 0, 0))),
                ((0, (0, 0, 0)), (7, (1, 1, 1))),
                ((3, (0, 1, 2)), (0, (0, 0, 0))),
            ),
        )
        paths = dict(feasible(plan))
        best = min(paths, key=lambda a: (-paths[a], a))
        price = infer(features(plan), (8, 7, 4))
        for k in range(1 + search(plan, (0, 0, 0)).entered):
            left, right = search(plan, (0, 0, 0), k), search(plan, price, k)
            self.assertGreaterEqual(right.reward, left.reward)
            self.assertLessEqual(right.upper, left.upper)
        self.assertEqual(search(plan, price).actions, best)


if __name__ == "__main__":
    unittest.main()
