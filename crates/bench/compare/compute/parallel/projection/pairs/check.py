"""Small exact checks for two couplings that only move to higher multipliers."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product


def raw(prior, low, high, m):
    """Sum raw ticket paths, retaining the first action, first success, and paid set."""
    total = sum(prior) * high

    @cache
    def visit(first, winner, seen):
        result = defaultdict(F)
        loop = 0
        for i, p in enumerate(prior):
            start = i if first is None else first
            paid = seen | {i}
            hit = i if winner is None else winner
            result[start, hit, paid] += p * low
            for count, end in ((m[i] - low, hit), (high - m[i], winner)):
                if not count:
                    continue
                # The paid set grows or a previously unknown winner becomes known.
                if paid == seen and end == winner:
                    loop += p * count
                    continue
                for key, chance in visit(start, end, paid).items():
                    result[key] += p * count * chance
        return {key: mass / (total - loop) for key, mass in result.items()}

    return visit(None, None, frozenset())


def move(high, source, target):
    """Conditional probability of taking the proposed action."""
    a = (high - source) * target
    b = (high - target) * source
    return F(a - b, a) if a > b else F(0)


def unordered(high, first, second):
    """Coefficient of value(second) minus value(first) for the unordered pair."""
    a = (high - first) * second
    b = (high - second) * first
    return F(a - b, a + b) if a + b else F(0)


def blocks(prior, paid, i):
    """Enumerate each accepted block rank conditional on the fresh prior label i."""
    if i not in paid:
        return {i: F(1)}
    total = sum(prior[j] * m for j, m in paid.items())
    result = defaultdict(F)
    for j, m in paid.items():
        for rank in range(prior[j] * m):
            result[j if rank >= prior[j] * paid[i] else i] += F(1, total)
    return result


class PairTests(unittest.TestCase):
    def check_menu(self, p, low, high, m):
        joint = defaultdict(F)
        for (i, j, paid), chance in raw(p, low, high, m).items():
            self.assertTrue({i, j} <= paid)
            joint[i, j] += chance
        self.assertEqual(sum(joint.values()), 1)
        u = [F(x, sum(p)) for x in p]
        mean = sum(w * x for w, x in zip(u, m, strict=True))
        pi = [w * x / mean for w, x in zip(u, m, strict=True)]
        new = defaultdict(F)
        for i, j in product(range(len(p)), repeat=2):
            r = move(high, m[i], m[j])
            self.assertTrue(0 <= r <= 1)
            if r:
                self.assertGreater(m[j], m[i])
            new[i, j] += joint[i, j] * r
            new[i, i] += joint[i, j] * (1 - r)
        for j in range(len(p)):
            self.assertEqual(sum(new[i, j] for i in range(len(p))), pi[j])
            self.assertEqual(sum(new[j, i] for i in range(len(p))), u[j])
        for i, j in combinations(range(len(p)), 2):
            x, y = joint[i, j], joint[j, i]
            a, b = move(high, m[i], m[j]), move(high, m[j], m[i])
            z = unordered(high, m[i], m[j])
            self.assertEqual(x, u[i] * u[j] * (high - m[i]) * m[j] / (high * mean))
            self.assertEqual(y, u[i] * u[j] * (high - m[j]) * m[i] / (high * mean))
            self.assertEqual(new[i, j], max(0, x - y))
            self.assertEqual(new[j, i], max(0, y - x))
            self.assertEqual(x - y, x * a - y * b)
            self.assertEqual(x - y, (x + y) * z)
            # Second moments along the common difference vector on this pair.
            moments = (x + y, x * a + y * b, x * a**2 + y * b**2, (x + y) * z**2)
            self.assertEqual(list(moments), sorted(moments, reverse=True))

    def test_ticket_paths(self):
        for m in product(range(1, 4), repeat=3):
            self.check_menu((1, 2, 4), 1, 3, m)
        top = 2**64 - 1
        self.check_menu((1, top - 3, 2), 2, top, (top - 1, 2, top))
        self.check_menu((2,), 1, 4, (3,))
        self.assertEqual(unordered(3, 3, 3), 0)
        self.assertEqual(unordered(3, 2, 2), 0)

    def test_wrong_coupling(self):
        # Equal prior, multipliers (1,2). Making the two labels independent breaks the move.
        chance = F(1, 2) + F(1, 2) * F(2, 3) * move(3, 1, 2)
        self.assertEqual(chance, F(3, 4))
        self.assertNotEqual(chance, F(2, 3))

    def test_block_ranks(self):
        p = (2, 1, 3, 1)
        m = (1, 3, 2, 3)
        for keep in product((False, True), repeat=len(p)):
            paid = {j: m[j] for j in range(len(p)) if keep[j]}
            weights = sum(p[j] * paid[j] for j in paid)
            mass = F(sum(p[j] for j in paid), sum(p))
            new = defaultdict(F)
            for i, count in enumerate(p):
                for j, chance in blocks(p, paid, i).items():
                    self.assertTrue(i == j or m[i] < m[j])
                    if i != j:
                        self.assertEqual(chance, F(p[j] * (m[j] - m[i]), weights))
                    new[j] += F(count, sum(p)) * chance
            for j, count in enumerate(p):
                target = (
                    mass * count * m[j] / weights if j in paid else F(count, sum(p))
                )
                self.assertEqual(new[j], target)

    def test_dependent_start(self):
        p, m = (1, 2), (1, 2)
        both = norm = fresh = reused = F(0)
        for (i, _, seen), chance in raw(p, 1, 3, m).items():
            paid = {j: m[j] for j in seen}
            high = [blocks(p, paid, k).get(1, 0) for k in range(2)]
            if len(seen) == 2:
                norm += chance
                both += chance * high[i]
            reused += chance * high[i]
            fresh += chance * (high[0] + 2 * high[1]) / 3
        self.assertEqual(norm, F(16, 35))
        self.assertEqual(both / norm, F(3, 4))
        self.assertNotEqual(both / norm, F(4, 5))
        self.assertEqual(reused, F(26, 35))
        self.assertEqual(fresh, F(382, 525))


if __name__ == "__main__":
    unittest.main()
