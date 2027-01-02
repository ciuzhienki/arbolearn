"""Synthetic finite trees and exact decision boundaries for the reverse KL sampler."""

import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import accumulate, islice, product
from unittest.mock import patch

import duel
from duel import Tree, _bounds, _dense, _fold, evaluate, plan


class Tape:
    def __init__(self, *values):
        self.values = iter(values)

    def randrange(self, stop):
        z = next(self.values)
        if not 0 <= z < stop:
            raise AssertionError((z, stop))
        return z


class Bits:
    def __init__(self, u):
        self.u = u
        self.bits = 0

    def randrange(self, stop):
        if stop != 2 or self.bits >= 2048:
            raise AssertionError((self.bits, stop))
        self.bits += 1
        self.u *= 2
        z = int(self.u)
        self.u -= z
        return z


class Answers:
    def __init__(self, scores, keys):
        self.scores = scores
        self.unread = set(keys)

    def __getitem__(self, i):
        self.unread.remove(i)
        return self.scores[i]


class Fork(Exception):
    pass


class Path:
    """Enumerate ideal independent Bernoulli calls along a bounded binary instance."""

    def __init__(self, path):
        self.path = iter(path)

    def pick(self, p):
        if not isinstance(p, F) or not 0 <= p <= 1:
            raise AssertionError(p)
        if p == 0 or p == 1:
            return int(p)
        bit = next(self.path, None)
        if bit is None:
            raise Fork(p)
        return bit

    def randrange(self, stop):
        if stop != 3:
            raise AssertionError(stop)
        return 2 * self.pick(F(1, 3))


PRIOR = (2, 1)
SCORES = (0, F(5, 9))


def dense_coin(prior, x, t, residual, rng):
    if prior != PRIOR or x != SCORES:
        raise AssertionError((prior, x))
    return rng.pick({(F(1, 2), True): F(4, 5), (2, False): F(2, 5)}[t, residual]), 0


def laws(k, limit):
    """Use exact dense coins to integrate over every capped prefix and contest."""
    paid, labels = Counter(), Counter()
    pending = [((), F(1))]
    with (
        patch.object(duel, "_coin", path_coin),
        patch.object(duel, "_dense", dense_coin),
    ):
        while pending:
            path, weight = pending.pop()
            rng = Path(path)
            try:
                batch = plan(PRIOR, 0, 1, F(1, 2), k, rng, limit=limit)
                answers = Answers(SCORES, batch.needs)
                r = evaluate(batch, answers, rng)
                if answers.unread or r.scores != tuple(SCORES[i] for i in r.winners):
                    raise AssertionError(r)
            except Fork as branch:
                (p,) = branch.args
                pending.extend(
                    ((path + (1,), weight * p), (path + (0,), weight * (1 - p)))
                )
            else:
                paid[batch.needs] += weight
                labels[r.winners] += weight
    return paid, labels


def path_coin(p, rng):
    return rng.pick(p)


class DuelTests(unittest.TestCase):
    def test_joint_distribution_and_paid_union(self):
        # For x in {0,d}, the mass z on d solves s(z - p) = dz(1 - z).
        for s, z in ((F(1, 2), F(3, 5)), (2, F(2, 5))):
            self.assertEqual(s * (z - F(1, 3)), SCORES[1] * z * (1 - z))
        self.assertEqual(2 * F(3, 5) - F(2, 5), F(4, 5))
        for k, limit in ((1, 1), (1, 3), (1, 4), (2, 1)):
            paid, labels = laws(k, limit)
            for pair in product((0, 1), repeat=k):
                self.assertEqual(
                    labels[pair], F(3 ** sum(pair) * 2 ** pair.count(0), 5**k)
                )
            self.assertEqual(sum(paid.values()), 1)
            for i, p in enumerate((F(2, 3), F(1, 3))):
                # A lone leaf or a complete split with two identical leaves.
                a = F(2, 3) * p
                self.assertEqual(
                    paid[i,], ((a + (a * a / 3 if limit >= 3 else 0)) / 2) ** k
                )

    def test_sparse_batch_reads_once_without_a_cache(self):
        for q in (F(1, 4), F(-1, 3)):
            batch = plan((3, 1), -1, 1, 2, 2, Tape(0, 1, 0, 2))
            self.assertEqual(batch.needs, (0,))
            r = evaluate(batch, Answers((q,), (0,)), Tape())
            self.assertEqual((r.winners, r.scores, r.dense_bits), ((0, 0), (q, q), 0))

    def test_equal_bounds_and_single_label(self):
        v = F(-4, 3)
        batch = plan((1, 3), v, v, 2, 3, Tape(0, 1, 3))
        self.assertEqual(batch.needs, ())
        self.assertEqual(evaluate(batch, {}, Tape()), ((0, 1, 1), (v,) * 3, 0))
        batch = plan((1,), -2, 0, 1, 3, Tape())
        self.assertEqual(batch.needs, (0,))
        self.assertEqual(evaluate(batch, {0: v}, Tape()).scores, (v,) * 3)

    def test_duplicate_labels_and_coverage_stop(self):
        batch = plan((1, 1), 0, 1, 1, 1, Tape(1, 1, 0, 0, 0, 0, 0, 1))
        self.assertEqual(batch.trees, (Tree((-1, -1, 0, 0, 1), 0),))
        self.assertEqual(evaluate(batch, [0, 1], Tape()).winners, (1,))
        batch = plan((1, 1), 0, 1, 1, 1, Tape(1, 1, 0, 0, 0, 1))
        self.assertEqual(batch.trees, (Tree((-1, -1, 0, 1), 1),))
        self.assertEqual(evaluate(batch, [0, 1], Bits(F(1, 9))).winners, (1,))

    def test_position_limit_retains_prefix_and_buys_every_label(self):
        batch = plan((1, 1, 2), 0, 1, 1, 1, Tape(1, 0, 0, 1), limit=3)
        self.assertEqual(batch.trees, (Tree((-1, 0, -1), 2),))
        self.assertEqual(batch.needs, (0, 1, 2))
        self.assertEqual(evaluate(batch, [1, 0, 0], Bits(F(0))).winners, (0,))
        self.assertEqual(
            _fold(batch.trees[0], lambda a, b: (a, b), iter("xy").__next__),
            (0, ("x", "y")),
        )

    def test_one_position_costs_more_than_the_corner(self):
        # Each choice of shape and first prior ticket has probability 1/8.
        batches = [
            plan((3, 1), 0, 1, 1, 1, Tape(bit, z), limit=1)
            for bit, z in product(range(2), range(4))
        ]
        hit = F(sum(1 in b.needs for b in batches), len(batches))
        self.assertEqual(hit, F(5, 8))
        self.assertGreater(hit, F(1, 2))  # Uncapped hit = sqrt(1/4).

    def test_left_child_and_implicit_holes(self):
        prefix = Tree((-1, -1, 0), 2)
        self.assertEqual(
            _fold(prefix, lambda a, b: (a, b), iter("xy").__next__), ((0, "x"), "y")
        )
        deep = Tree((-1,) * 1500 + (0,), 1500)
        self.assertEqual(_fold(deep, lambda a, b: a + b, lambda: 1), 1500)
        for tree in (Tree((-1, 0), 0), Tree((0,), 1), Tree((0, 1), 0)):
            with self.assertRaises(ValueError):
                _fold(tree, max, lambda: 1)

    def test_direct_contest_with_scaled_rational_scores(self):
        # R = 3, t = 2 and the winning threshold for the lower label is 2/9.
        for a, b in ((1, 2), (2, 1)):
            batch = plan(PRIOR, -1, 2, 6, 1, Tape(2, 0, a, 0, b))
            self.assertEqual(batch.trees, (Tree((-1, a - 1, b - 1), 0),))
            scores = (-1, F(2, 3))
            outcomes = [evaluate(batch, scores, Tape(z)) for z in range(9)]
            self.assertEqual(sum(r.winners == (0,) for r in outcomes), 2)
            self.assertTrue(all(r.scores == (scores[r.winners[0]],) for r in outcomes))

    def test_residual_and_hole_disagree_with_the_full_posterior(self):
        # U = 1/3 and 1/2 lie between the cumulative probabilities 1/5, 2/5, 3/5.
        batch = plan(PRIOR, 0, 1, F(1, 2), 1, Tape(1))
        self.assertEqual(batch.trees, (Tree((), 0),))
        self.assertEqual(batch.needs, (0, 1))
        self.assertEqual(evaluate(batch, SCORES, Bits(F(1, 3))).winners, (1,))
        self.assertEqual(_dense(PRIOR, SCORES, F(1, 2), False, Bits(F(1, 3)))[0], 0)
        batch = plan(PRIOR, 0, 1, F(1, 2), 1, Tape(0, 2), limit=1)
        self.assertEqual(batch.trees, (Tree((-1,), 2),))
        self.assertEqual(evaluate(batch, SCORES, Bits(F(1, 2))).winners, (0,))
        self.assertEqual(_dense(PRIOR, SCORES, F(1, 2), False, Bits(F(1, 2)))[0], 1)
        self.assertEqual(_dense(PRIOR, SCORES, F(2), False, Bits(F(1, 2)))[0], 0)
        for d, row in enumerate(islice(_bounds(PRIOR, SCORES, F(1, 2), True), 48)):
            a, b = row[0]
            self.assertTrue(a <= F(1, 5) <= b)
            self.assertLessEqual(b - a, F(27, 2**d))

    def test_exact_cdf_enclosure(self):
        x = (0, F(1, 3), F(2, 3), 1)
        target = (F(1, 20),) * 3 + (F(17, 20),)
        m = sum(v * p for v, p in zip(x, target, strict=True))
        for s in (F(1, 8), F(1), F(2)):
            prior = tuple(
                int(9600 * p * (s + m - v) / s) for v, p in zip(x, target, strict=True)
            )
            self.assertEqual(sum(prior), 9600)
            for row in islice(_bounds(prior, x, s, False), 32):
                for (a, b), q in zip(row, accumulate(target[:-1]), strict=True):
                    self.assertTrue(a <= q <= b)

    def test_exactness_near_criticality_and_cdf_boundaries(self):
        # At t=1 with prior (3/4,1/4) the lower score wins half the time.
        for sign in (-1, 1):
            u = F(1, 2) + F(sign, 2**120)
            label, bits = _dense((3, 1), (0, 1), F(1), False, Bits(u))
            self.assertEqual(label, int(sign > 0))
            self.assertGreaterEqual(bits, 120)
        # A deterministic tape exactly at the CDF can remain undecided.
        for row in islice(_bounds((3, 1), (0, 1), F(1), False), 128):
            lo, hi = row[0]
            self.assertTrue(lo < F(1, 2) < hi)
        # At the extreme corner only the higher score survives.
        t = 1 - F(1, 2**80)
        label, bits = _dense((1, 1), (0, 1), t, True, Bits(F(1, 3)))
        self.assertEqual(label, 1)
        self.assertGreater(bits, 70)

    def test_tiny_prior_has_positive_dense_probability(self):
        # The higher score has mass sqrt(p) = 2**-90 at t=1.
        prior = (2**180 - 1, 1)
        for exponent, expected in ((89, 0), (91, 1)):
            u = 1 - F(1, 2**exponent)
            self.assertEqual(_dense(prior, (0, 1), F(1), False, Bits(u))[0], expected)
        batch = plan((2**1100, 1), 0, 1, 1, 1, Tape(0, 2**1100))
        self.assertEqual(batch.needs, (1,))

    def test_invalid_queries(self):
        for p in ((), (True,), (1.0,), (0,), (-1,)):
            with self.assertRaises(ValueError):
                plan(p, 0, 1, 1, 1, Tape())
        for lo, hi, t, k in (
            (1, 0, 1, 1),
            (0, 1, 0, 1),
            (0, 1, 1, 0),
            (0, 1, 1, True),
            (0, 1.0, 1, 1),
        ):
            with self.assertRaises(ValueError):
                plan(PRIOR, lo, hi, t, k, Tape())
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                plan(PRIOR, 0, 1, 1, 1, Tape(), limit=limit)
        batch = plan(PRIOR, 0, 1, F(1, 2), 1, Tape(1))
        for q in (-1, 2, 0.5, False):
            with self.assertRaises(ValueError):
                evaluate(batch, (0, q), Tape())
        with self.assertRaises(KeyError):
            evaluate(batch, {0: 0}, Tape())


if __name__ == "__main__":
    unittest.main()
