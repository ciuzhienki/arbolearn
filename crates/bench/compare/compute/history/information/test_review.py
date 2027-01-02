"""Check grouped evidence and compare the planner with joint offer enumeration."""

import math
import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

import review


def joint_offers():
    """Build joint choices in product order, using leg vectors for capacity."""
    legs = ((0, 1, 0), (1, 0, 1), (1, 0, 0)) * 2
    fares = (1200, 800, 600, 800, 500, 300)
    groups = ((2, 5), (0, 1), (3, 4))
    weights = (10, 5, 5, 5, 10, 8)
    outside = (2, 5, 10)
    moves = []
    for mask in range(64):
        selected = {i for i in range(6) if mask & (1 << i)}
        outcomes = []
        for j, row in enumerate(groups):
            total = outside[j] + sum(weights[k] for k in row if k in selected)
            for i in row:
                if i in selected:
                    outcomes.append((j, legs[i], fares[i], weights[i] / total))
        moves.append(outcomes)
    return moves


def exhaustive(shares):
    moves = joint_offers()
    truth = (0.2, 0.3, 0.5)
    graph = {}
    for state in product(range(11), range(6), range(6)):
        options = []
        for offer in moves:
            menu = []
            for j, legs, fare, p in offer:
                after = tuple(s - n for s, n in zip(state, legs, strict=True))
                if min(after) < 0:
                    break
                menu.append((after, fare, p * shares[j], p * truth[j]))
            else:
                options.append(menu)
        graph[state] = options
    model = actual = dict.fromkeys(graph, 0.0)
    for _ in range(30):
        plan, value = {}, {}
        for s, options in graph.items():
            best = -math.inf
            for menu in options:
                x = model[s]
                for dest, fare, p, _ in menu:
                    x += p * (fare + model[dest] - model[s])
                if x > best + 1e-9:
                    best = x
                    value[s] = actual[s] + math.fsum(
                        t * (fare + actual[dest] - actual[s])
                        for dest, fare, _, t in menu
                    )
            plan[s] = best
        model, actual = plan, value
    return actual[10, 5, 5]


class Check(unittest.TestCase):
    def test_observations(self):
        x, regret, estimate = review.signals()
        self.assertEqual(regret, F(1, 25))
        self.assertEqual(x, F(1, 5))
        ordered = list(product(range(5), repeat=2))
        self.assertEqual(
            estimate, sum(1 if a == 0 else F(b == 0, 2) for a, b in ordered) / 25
        )

    def test_inventory(self):
        shift, prior, optimal = review.inventory()
        self.assertAlmostEqual(shift, 58.5)
        self.assertAlmostEqual(optimal - prior, 2.555695, places=6)

    def test_joint_offers(self):
        for shares in ((0.2, 0.3, 0.5), (1 / 3,) * 3):
            self.assertAlmostEqual(exhaustive(shares), review.revenue(shares), places=7)

    def test_probabilities(self):
        sales = (F(13, 75), F(9, 40), F(3, 10))
        p = (*sales, 1 - sum(sales))
        mass = defaultdict(F)
        for path in product(range(4), repeat=5):
            counts = tuple(path.count(j) for j in range(3))
            mass[counts] += math.prod(p[j] for j in path)
        self.assertEqual({c: w for c, _, w in review.histories()}, dict(mass))
        self.assertEqual(len(mass), 56)
        self.assertEqual(review.corrected(sales), review.SHARES)

    def test_estimates(self):
        for counts, unsold, _ in review.histories():
            fitted = review.likelihood(counts, unsold)
            self.assertAlmostEqual(sum(fitted), 1)
            miss = sum(a * b for a, b in zip(fitted, review.MISS, strict=True))
            # The concave likelihood's active derivatives equal the sample size.
            for n, p, r in zip(counts, fitted, review.MISS, strict=True):
                derivative = unsold * r / miss
                if p:
                    self.assertAlmostEqual(n / p + derivative, 5)
                else:
                    self.assertEqual(n, 0)
                    self.assertLessEqual(derivative, 5 + 1e-10)
            # Expand no-sale events individually and integrate over the simplex.
            totals = [F()] * 3
            for kinds in product(range(3), repeat=unsold):
                sales = [n + kinds.count(j) for j, n in enumerate(counts)]
                w = math.prod(review.MISS[j] for j in kinds)
                w *= math.prod(math.factorial(n) for n in sales)
                for j, n in enumerate(sales):
                    totals[j] += w * (n + 1)
            expected = tuple(x / sum(totals) for x in totals)
            self.assertEqual(expected, review.posterior(counts, unsold))


if __name__ == "__main__":
    unittest.main()
