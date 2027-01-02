"""Independent checks of the sign sampler and its query accounting."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from random import Random

import certificate as c
import contest
import majority

HALF = F(1, 2)
ONE = F(1)


def signed(n, x):
    p = (1 + x) / 2
    return sum(
        (1 if 2 * k > n else -1) * comb(n, k) * p**k * (1 - p) ** (n - k)
        for k in range(n + 1)
    )


def integral(t, a, j):
    return (
        sum(
            (-1) ** i * comb(j, i) * (1 - a ** (-2 * i - 1)) / (2 * i + 1)
            for i in range(j + 1)
        )
        / t
    )


class Bits:
    def __init__(self, *words, choices=()):
        self.words = iter(words)
        self.choices = iter(choices)

    def randrange(self, stop):
        denominator, value = next(self.choices)
        assert stop == denominator and 0 <= value < stop
        return value

    def getrandbits(self, bits):
        answer = next(self.words)
        assert 0 <= answer < 2**bits
        return answer


class SignTests(unittest.TestCase):
    def test_odd_votes(self):
        for n in (1, 3, 5, 7):
            probs = tuple(F(j + 1, n + 1) for j in range(n))
            vote = sum(
                prod(
                    p if sign > 0 else 1 - p
                    for sign, p in zip(path, probs, strict=True)
                )
                for path in product((-1, 1), repeat=n)
                if sum(path) > 0
            )
            self.assertEqual(majority.law(probs), vote)
            self.assertEqual(majority.winner((1,) * n, Bits()), 1)
        self.assertEqual(majority.law(()), HALF)
        self.assertEqual(majority.winner((), Bits(0)), -1)
        self.assertEqual(majority.winner((), Bits(1)), 1)
        for path in ((-1, 1), (0, 1, 1)):
            with self.assertRaises(ValueError):
                majority.winner(path, Bits())

    def test_majority_derivative(self):
        for j in range(8):
            n = 2 * j + 1
            for i in range(-6, 7):
                x = F(i, 7)
                p = (1 + x) / 2
                derivative = sum(
                    comb(n, k) * p**k * (1 - p) ** (n - k) * (k / p - (n - k) / (1 - p))
                    for k in range(j + 1, n + 1)
                )
                self.assertEqual(derivative, c.signed_majority(n) * (1 - x * x) ** j)
                if j:
                    diff = x * comb(2 * j, j) * (p * (1 - p)) ** j
                    self.assertEqual(signed(n, x) - signed(n - 2, x), diff)

    def test_unrevealed_bits(self):
        self.assertEqual(majority.width(F(0), Bits()), 0)
        with self.assertRaises(ValueError):
            majority.width(-1, Bits())
        self.assertEqual(majority.width(1, Bits(62000)), 0)
        self.assertEqual(majority.width(1, Bits(10000, 1, 1)), 1)
        self.assertEqual(majority.width(1, Bits(20000, 1, 65000, 1, 1)), 3)
        # The exact activation threshold is 1/3 when t=3/4.
        self.assertEqual(majority.width(F(3, 4), Bits(21845, 65000)), 0)
        self.assertEqual(majority.width(F(3, 4), Bits(21845, 1, 1, 1)), 1)
        # First cells straddle the geometric stopping boundary at 16/25.
        self.assertEqual(majority.width(1, Bits(16384, 0, 41943, 1, 0, 0)), 1)

    def test_irrational_schedule(self):
        # Independently integrate over the underlying uniform by binomial expansion.
        for t, a in ((F(3, 4), F(5, 4)), (F(4, 3), F(5, 3))):
            expected = tuple(integral(t, a, j) for j in range(12))
            self.assertEqual(c.exact_weights(t, a, 12), expected)
            weights, r = c.series(t)
            for q, (lo, hi) in zip(expected, weights[: len(expected)], strict=True):
                self.assertTrue(lo <= q <= hi)
            self.assertTrue(
                sum(a for a, _ in weights)
                <= t / (1 + a)
                <= sum(b for _, b in weights) + r
            )
        # For t=1 the irrational activation is sqrt(2)-1.
        lo, hi = c.active(ONE)
        self.assertLessEqual((1 + lo) ** 2, 2)
        self.assertGreaterEqual((1 + hi) ** 2, 2)

    def test_signed_target_and_tail(self):
        t = F(3, 4)
        a = F(5, 4)
        prob = (a - 1) / t
        weights = c.exact_weights(t, a, 25)
        tail = prob - sum(weights)
        ratio = 1 - 1 / a**2
        self.assertTrue(0 < tail < prob * ratio ** len(weights))
        loaded = sum((2 * j + 1) * w for j, w in enumerate(weights))
        expected = prob * (2 * a * a + 2 * a - 1) / 3
        self.assertTrue(
            loaded
            <= expected
            <= loaded
            + prob * ratio ** len(weights) * (2 * len(weights) + 1 + 2 * t * t)
        )
        for x in (-ONE, F(-1, 31), F(0), F(1, 1000), F(1, 3), ONE):
            known = sum(w * signed(2 * j + 1, x) for j, w in enumerate(weights))

            # h solves 2 h = tx(1-h²), increasing residual over this interval.
            def residual(v, x=x):
                return 2 * v - t * x * (1 - v * v)

            self.assertLessEqual(residual(known - tail), 0)
            self.assertGreaterEqual(residual(known + tail), 0)

    def test_nine_vote_reversal(self):
        old, new, eps = c.cheaper()
        self.assertEqual(sum(old), sum(new))
        self.assertEqual(eps, F(2728, 10921875))
        self.assertTrue(min(new) > 0 and new[4] > eps)
        gain = sum(
            (2 * j + 1) * (a - b) for j, (a, b) in enumerate(zip(old, new, strict=True))
        )
        self.assertEqual(gain, F(12, 7) * eps)
        self.assertEqual(gain, F(10912, 25484375))
        # Compare every probability after elevating each kernel to degree nine.
        for plus in range(10):

            def response(j, plus=plus):
                n = 2 * j + 1
                return sum(
                    (1 if 2 * r > n else -1)
                    * F(comb(plus, r) * comb(9 - plus, n - r), comb(9, n))
                    for r in range(n + 1)
                )

            delta = sum((new[i] - old[i]) * response(i) for i in range(5))
            self.assertEqual(delta, 2 * eps * ((plus == 8) - (plus == 1)))

    def test_shared_noise_failure(self):
        # Duplicating one sign has mean x for every nonempty group.
        t, a = F(3, 4), F(5, 4)
        x = HALF
        reused = x * t / (1 + a)
        self.assertLess(2 * reused, t * x * (1 - reused**2))


class ContestTests(unittest.TestCase):
    def test_contest(self):
        rows = {0: F(0), 1: ONE, 2: F(1, 4)}
        rng = Random(4)
        self.assertEqual(contest.score((-1, 0, 1), rows, rng), ONE)
        self.assertEqual(contest.score((-1, 1, 0), rows, rng), ONE)
        self.assertEqual(contest.score((-1, 2, 2), rows, rng), F(1, 4))
        self.assertEqual(contest.needs(((-1, 1, 0), (-1, 1, 2))), (0, 1, 2))
        with self.assertRaises(ValueError):
            contest.tree(lambda: 0, ONE, rng)

    def test_tree_threshold_and_comparison(self):
        for first in range(5):
            labels = iter((0, 1))
            rng = Bits(choices=((5, first), (5, 3), (5, 0)))
            tree = contest.tree(labels.__next__, 4, rng)
            self.assertEqual(tree, (0,) if first < 4 else (-1, 0, 1))
        rows = {0: F(1, 4), 1: HALF}
        scores = [
            contest.score((-1, 0, 1), rows, Bits(choices=[(8, i)])) for i in range(8)
        ]
        self.assertEqual(scores, [rows[0]] * 3 + [rows[1]] * 5)
        with self.assertRaises(ValueError):
            contest.tree(lambda: True, 4, Bits(choices=[(5, 0)]))

    def test_fresh_noisy_leaves(self):
        # Two slots hold independent Bernoulli observations of one action.
        scores = [
            contest.score((-1, 0, 1), {0: a, 1: b}, Random(0))
            for a, b in product((0, 1), repeat=2)
        ]
        self.assertEqual(scores, [0, 1, 1, 1])
        # The full recursion takes a maximum at every comparison.
        l, h = c.contest_hit(HALF, F(4))
        self.assertTrue(F(56, 100) < l < h < F(57, 100))
        self.assertLessEqual(l * l + 3 * l, 2)
        self.assertGreaterEqual(h * h + 3 * h, 2)

    def test_realized_batch(self):
        # Three contests, one shared score and one comparison of 1/4 with 1/2.
        def sample(signs=None):
            labels = iter((0, 1, 1, 2))
            paid = []

            def rows(ids):
                self.assertIsNone(next(labels, None))
                paid.append(ids)
                return {0: F(1, 4), 1: HALF, 2: F(2, 3)}

            tickets = [(5, i) for i in (4, 3, 0, 2, 1)] + [(8, 2)]
            if signs is not None:
                tickets.extend(zip((4, 2, 3), signs, strict=True))
            rng = Bits(20000, 1, 65000, 1, 1, choices=tickets)
            answer = contest.sample(
                ONE, 4, labels.__next__, rows, rng, teacher=signs is None
            )
            self.assertEqual(paid, [(0, 1, 2)])
            self.assertIsNone(next(rng.choices, None))
            return answer

        self.assertEqual(sample(), F(11, 24))
        strings = product(range(4), range(2), range(3))
        self.assertEqual(sum(sample(s) == 1 for s in strings), 11)

    def test_row_witnesses(self):
        # Invert the two-action posterior equation for a known target mass.
        z = F(2, 5)
        for lam in (F(4), F(8)):
            for method, delta in ((c.contest_hit, 1), (c.contest_low, -1)):
                prior = z - delta * z * (1 - z) / lam
                l, h = method(prior, lam)
                self.assertTrue(l <= z <= h)
                self.assertLess(h - l, F(1, 10**20))
        for lam, p in ((1, HALF), (4, -1), (4, 2)):
            with self.assertRaises(ValueError):
                c.row_bounds(ONE, lam, p)

    def test_contest_identity(self):
        # Scores have a prescribed posterior at child penalty four.
        q = (F(0), F(1, 4), F(1, 2), F(1))
        target = (F(1, 5), F(1, 5), F(1, 5), F(2, 5))
        v = sum(a * b for a, b in zip(q, target, strict=True))
        p = tuple(b * (4 + v - a) / 4 for a, b in zip(q, target, strict=True))
        direct = [F(4, 5) * r for r in p]
        for i, j in product(range(4), repeat=2):
            win = (1 + q[i] - q[j]) / 2
            direct[i] += target[i] * target[j] * win / 5
            direct[j] += target[i] * target[j] * (1 - win) / 5
        self.assertEqual(tuple(direct), target)

    def test_one_batch(self):
        rng = Random(3)
        seen = []

        def oracle(ids):
            self.assertEqual(ids, tuple(sorted(set(ids))))
            seen.append(ids)
            return {j: F(j, 3) for j in ids}

        for i in range(12):
            seen.clear()
            x = contest.sample(
                ONE, 4, lambda: rng.randrange(4), oracle, rng, teacher=bool(i % 2)
            )
            self.assertLessEqual(len(seen), 1)
            if i % 2:
                self.assertTrue(0 <= x <= 1)
            else:
                self.assertIn(x, (-1, 1))

    def test_deletion_screen(self):
        # Coefficients of each power from repeated multiplication.
        u = [F(0), F(4, 3)]

        def coeff(degree, power):
            if not power:
                return int(degree == 0)
            return sum(
                u[i] * coeff(degree - i, power - 1)
                for i in range(1, min(degree + 1, len(u)))
            )

        for n in (2, 3, 4):
            u.append(
                sum(coeff(n, j) / F(3 ** (j - 1)) for j in range(2, n + 1))
                + sum(
                    coeff(n - 1, j) * (F(4, 3) ** (j + 1) - 1) / 4 ** (j - 1)
                    for j in range(1, n)
                )
            )
        l2, l3, l4 = (
            factor * sum(2 ** (j - 1) * coeff(n, j) for j in range(1, n + 1))
            for n, factor in ((2, 2), (3, 6), (4, 24))
        )
        self.assertEqual((l2, l3, l4), (F(280, 27), F(10576, 81), F(1649120, 729)))

        def slack(n):
            return l2 / (2 * (n - 1)) + (l3 / 3 + 3 * l4 / 4) / (2 * (n - 1) * (n - 2))

        self.assertGreater(slack(57), F(3, 8))
        self.assertLess(slack(58), F(3, 8))

    def test_costs(self):
        for t in (F(1, 4), HALF, ONE, F(2), F(4)):
            tables, tail = c.series(t)
            self.assertLess(tail, F(1, 10**18))
            lo = sum((2 * j + 1) * a for j, (a, _) in enumerate(tables))
            hi = sum((2 * j + 1) * b for j, (_, b) in enumerate(tables))
            hi += tail * (2 * len(tables) + 1 + 2 * t * t)
            self.assertTrue(lo <= c.cost(t)[0] <= c.cost(t)[1] <= hi)
            for _, prior in c.cases():
                costs = [(n, c.row_bounds(t, F(4), p)) for n, p in prior]
                l, u, r = (sum(n * q[j] for n, q in costs) for j in range(3))
                self.assertTrue(r <= u and l <= u)
                self.assertLess(u - l, F(1, 10**14))
                self.assertLess(u / r, F(6571, 1000))
                self.assertLess(l, F(4, 3) * hi)
        a, b, r = c.row_bounds(HALF, F(4), F(1, 362))
        self.assertTrue(F(39098, 100000) < 362 * a <= 362 * b < F(391, 1000))
        self.assertLess(b / r, F(1389, 1000))


if __name__ == "__main__":
    unittest.main()
