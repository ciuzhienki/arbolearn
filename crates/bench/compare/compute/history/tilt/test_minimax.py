"""Small exact checks independent of the original score and product calculators."""

from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
from unittest import TestCase, main

HALF = Q(1, 2)


def chance(gap, n):
    p = (1 + gap) / 2
    return sum(
        comb(n, j)
        * p**j
        * (1 - p) ** (n - j)
        * (1 if 2 * j > n else HALF if 2 * j == n else 0)
        for j in range(n + 1)
    )


def optimal(gap, n):
    """Adaptive Bayes recursion under the binary lower-bound alternatives."""

    @cache
    def solve(k, positive, negative):
        scores = [max(positive, negative)]
        if k:
            for action in (-1, 1):
                p = (1 + action * gap) / 2
                scores.append(
                    solve(k - 1, positive * p, negative * (1 - p))
                    + solve(k - 1, positive * (1 - p), negative * p)
                )
        return max(scores)

    return solve(n, HALF, HALF)


def raw(rows):
    """Uniform fresh states. Return a pair of action means at each one."""
    return [(Q(a), Q(b)) for a, b in rows]


def outcomes(x):
    return ((0, 1 - x), (1, x))


def votes(rows, same):
    """Enumerate all choices of state identities, actions, and independent draws of the bits."""
    single = {1: Q(), -1: Q()}
    pair = {-2: Q(), 0: Q(), 2: Q()}
    for state in rows:
        for a, r in zip((1, -1), state, strict=True):
            for bit, p in outcomes(r):
                single[a * (2 * bit - 1)] += p / (2 * len(rows))
        others = [state] if same else rows
        for other in others:
            for (c, p), (d, v) in product(outcomes(state[0]), outcomes(other[1])):
                pair[2 * (c - d)] += p * v / (len(rows) * len(others))
    return single, pair


def score(rows, n, group):
    single, pair = votes(rows, group == "paired")
    inputs = (
        n * [single] if group == "random" else [pair] * (n // 2) + [single] * (n % 2)
    )
    hist = {0: Q(1)}
    for step in inputs:
        update = {}
        for old, prob in hist.items():
            for vote, weight in step.items():
                total = old + vote
                update[total] = update.get(total, Q()) + prob * weight
        hist = update
    if sum(hist.values()) != 1:
        raise ValueError("incomplete history")
    return sum(w for k, w in hist.items() if k > 0) + hist.get(0, Q()) / 2


class Bounds(TestCase):
    def test_adaptive_and_parity(self):
        for d in (Q(1, 101), Q(1, 4), Q(4, 5), Q(1)):
            for n in range(1, 11):
                self.assertEqual(chance(d, n), optimal(d, n))
                if n % 2 == 0:
                    self.assertEqual(chance(d, n - 1), chance(d, n))
                if d == 1:
                    self.assertEqual(chance(d, n), 1)

    def test_covariance_direction(self):
        # Two equally likely state types. Both action means are chosen from a coarse grid.
        counts = set()
        for a, b, c, d in product(range(4), repeat=4):
            diff = Q(a + c - b - d, 6)
            if diff <= 0:
                continue
            samples = raw([(Q(a, 3), Q(b, 3)), (Q(c, 3), Q(d, 3))])
            covariance = (a - c) * (b - d)
            offset = a + b + c + d - 6
            counts.add((covariance > 0) - (covariance < 0))
            for n in range(1, 8):
                random = score(samples, n, "random")
                fresh = score(samples, n, "fresh")
                paired = score(samples, n, "paired")
                self.assertEqual(random, chance(diff, n))
                self.assertGreaterEqual(fresh, random)
                self.assertEqual(fresh > random, bool(n >= 3 and offset))
                self.assertEqual(paired > fresh, n >= 3 and covariance > 0)
                self.assertEqual(paired < fresh, n >= 3 and covariance < 0)
        self.assertEqual(counts, {-1, 0, 1})

    def test_examples(self):
        contrast = raw([(".75", ".25")] * 3 + [(".25", ".75")])
        offset = raw([(".375", ".125"), (".875", ".625")])
        for rows, value in [(contrast, ".671875"), (offset, ".69921875")]:
            self.assertEqual(score(rows, 4, "fresh"), Q(".68359375"))
            self.assertEqual(score(rows, 4, "paired"), Q(value))
        self.assertEqual(chance(HALF, 4), Q(".84375"))
        for b, a, theta in product((Q(1, 4), Q(3, 4)), (1, -1), (1, -1)):
            r = b + Q(theta * a, 8)
            sign = 1 if (2 * r) % 1 > HALF else -1
            self.assertEqual(a * sign, theta)


if __name__ == "__main__":
    main()
