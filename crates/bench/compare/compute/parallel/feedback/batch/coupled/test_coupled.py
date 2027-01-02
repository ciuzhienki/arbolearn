"""Small exact cases for the joint law and its sparse update."""
# usage: python3 -BS test_coupled.py

import unittest
from collections import Counter
from fractions import Fraction as F

from certificate.direct import EXAMPLE, expression
from exchange import roles, trial
from interpret import graph
from joint import closed, compressed, extra, raw_law, verify
from sparse import conditional, race, sign, two
from support import check_cost, moments, obstruction
from uniform import imbalance, rare


class Coupled(unittest.TestCase):
    def test_orientation_including_ties(self):
        self.assertEqual(roles(0, 1, (2, 3), (2, 1)), 0)
        self.assertEqual(roles(0, 1, (3, 2), (2, 3)), 1)
        self.assertEqual(roles(0, 1, (4, 2), (2, 1)), F(1, 2))
        self.assertEqual(roles(0, 1, (4, 5), (2, 1)), F(1, 5))
        with self.assertRaises(ZeroDivisionError):
            roles(0, 1, (2, 3), (2, 3))

    def test_averaging_both_slots_strictly_improves(self):
        case = (2, 1, 4), 2, 1, 6, (3, 4, 5), (2, 2, 4)
        (base, both, one), _ = trial(case)
        self.assertEqual(both, F(81392434148, 6137882375625))
        self.assertLess(both, base)
        self.assertGreater(one, base)
        trial(((3, 2, 1), 3, 1, 10, (1, 2, 3), (3, 6, 9)), (0, 1, -3))

    def test_shortcut_finite_failure(self):
        lower, _, upper = rare(2)
        self.assertGreater(lower, 1.11)
        self.assertLess(upper, 0.75)
        imbalance(((1, 1), 2, 1, 4, (3, 1), (1, 3)))

    def test_a_remaining_role_can_win_the_same_gap(self):
        case = (1, 1), 2, 1, 2, (2, 1), (1, 2)
        start = frozenset([0, 1]), 0
        hit = ((), 0, 1)
        exact = raw_law(case)(*start)
        self.assertEqual(exact[hit], F(1, 3))
        self.assertEqual(compressed(case)(*start), exact)
        self.assertEqual(compressed(case, ablate="once")(*start)[hit], F(1, 4))
        self.assertNotIn(hit, compressed(case, ablate="drop")(*start))

    def test_ordered_pairs_and_terminal_sets(self):
        case = (1, 2, 0, 3), 3, 1, 4, (3, 1, 4, 1), (1, 3, 2, 4)
        self.assertEqual(verify(case)[2], len(closed(case)) ** 2)
        verify(((2, 1), 4, 3, 3, (3, 3), (3, 3)))

    def test_zero_at_different_scales(self):
        case = (2, 3, 5), 2, 1, 6, (1, 2, 3), (2, 4, 6)
        self.assertEqual(two(case), (0, 0))

    def test_numerators_before_rounding(self):
        a = 2**64 - 1
        edge = (a * (a - 2), (a - 1) ** 2)
        self.assertEqual(float(edge[0]), float(edge[1]))
        chance, cost = race(edge, (1, a * a))
        self.assertGreater(chance[0], 0)
        self.assertLess(chance[0], F(1, 2**128))
        self.assertLessEqual(cost, 16)
        self.assertEqual(race(edge, edge)[0], [F(1, 2)] * 2)

    def test_signed_heavy_entry(self):
        self.assertEqual(sign(list(map(F, [1, 7, 3, 1])), 2), (74, 1))
        case = next(extra())
        counts = Counter()
        conditional(case, two(case)[0], counts)
        self.assertEqual(counts["strict saving"], 1)
        self.assertEqual(counts["compression cost"], 1)

    def test_edge_load(self):
        for k in range(2, 32):
            edges = list(graph(k))
            self.assertEqual(sum(x[2] for x in edges), k)
            degree = Counter()
            for a, b, w in edges:
                self.assertNotEqual(a, b)
                degree[a] += w
                degree[b] += w
            self.assertEqual(degree, {i: 2 for i in range(k)})

    def test_two_slots_fail_at_four_lists(self):
        lower, upper = obstruction(4, F(1, 2), 128, F(1, 8))
        self.assertEqual((lower, upper), (F(5105, 10112), F(379, 756)))

    def test_odd_budget_and_overlapping_collisions(self):
        self.assertEqual(moments(3, (1, 2, 5), (1, -2, 7)), 27)
        raw, events, cost = check_cost([F(-2), F(1), F(1)], (1, 1, 1), offsets=True)
        self.assertEqual((raw, events, cost), (6, 0, 2))
        check_cost(list(map(F, [0, 2, -1, -1])), (2, 1, 1, 1), offsets=True)

    def test_discarded_jensen_remainder(self):
        main, extra = expression(EXAMPLE, 1)
        self.assertLess(main, 0)
        self.assertGreater(main + extra, 0)


if __name__ == "__main__":
    unittest.main()
