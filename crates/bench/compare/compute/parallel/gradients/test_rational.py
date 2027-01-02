"""Exact synthetic checks of conditioning, cross-fitting and packet independence."""

import unittest
from fractions import Fraction as F
from itertools import permutations, product
from math import factorial

from rational import estimate, winner

LOW, HIGH = 6_171_993, 45_605_201


def binary(rows):
    policy, value = estimate((1, 1), 1, 2, rows, {0: (1, -1), 1: (2, 1)})
    assert sum(policy) == 1
    return policy[1], value


def permuted(prior, low, high, rows, answers):
    """Average the ordered corrections by enumerating ticket positions."""
    x = {i: F(m, high) for i, (m, _) in answers.items()}
    q = {i: F(v) for i, (_, v) in answers.items()}
    total = [F(0)] * (len(prior) + 1)
    for k, row in enumerate(rows):
        h = {i for j, r in enumerate(rows) if j != k for i in r}
        c = sum(x[i] for i in h) / len(h)
        d = sum(x[i] * q[i] for i in h) / sum(x[i] for i in h)
        m = [x[i] if i in h else c for i in range(len(prior))]
        t = [q[i] if i in h else d for i in range(len(prior))]
        w = [p * a for p, a in zip(prior, m, strict=True)]
        b = [a / sum(w) for a in w]
        v = sum(a * y for a, y in zip(b, t, strict=True))
        for j, y in enumerate((*b, v)):
            total[j] += y
        for order in permutations(row):
            left = F(1, factorial(len(row)))
            for i in order:
                for j, y in enumerate(b):
                    total[j] += left * (x[i] - m[i]) * ((i == j) - y)
                total[-1] += left * (x[i] * (q[i] - v) - m[i] * (t[i] - v))
                left *= (1 - x[i]) / (1 - F(low, high))
    return tuple(y / len(rows) for y in total[:-1]), total[-1] / len(rows)


class RationalTests(unittest.TestCase):
    def test_paid_coordinates_and_position_average(self):
        prior = (1, 4, 7, 2, 11, 3)
        rows = ((3, 4, 3, 0, 2), (1, 1), (1, 1), (4,))
        answers = {0: (2, -1), 1: (3, F(-2, 3)), 2: (7, 1), 3: (4, 0), 4: (6, F(1, 2))}
        expected = permuted(prior, 2, 7, rows, answers)

        class Once:
            def __getitem__(self, i):
                return answers.pop(i)

        self.assertEqual(estimate(prior, 2, 7, rows, Once()), expected)
        self.assertFalse(answers)

    def test_random_length_and_leave_one_out(self):
        # With three pure pilot lists, the held list has just one missing label.
        for length in range(1, 6):
            for row in product(range(2), repeat=length):
                n, m = row.count(0), row.count(1)
                for pilot in (0, 1):
                    if pilot:
                        ratio = F(n, m + 1)
                        policy, value = F(1, 2) + ratio / 4, 1 - ratio
                    else:
                        policy, value = F(1, 2) + F(m > 0, 4), F(2 * (m > 0) - 1)
                    if 1 - pilot in row:
                        # The other folds observe both actions.
                        policy, value = (policy + 2) / 4, (value + 1) / 4
                    self.assertEqual(binary((row,) + ((pilot,),) * 3), (policy, value))

        # Exact infinite tail. Both ordered corrections restart after a live low.
        mean = F(1, 2) / (1 - F(1, 4))
        target = F(2, 3), F(1, 3)
        self.assertEqual((F(1, 2) + mean / 4, 2 * mean - 1), target)
        self.assertEqual((F(1, 2) + mean / 4, 1 - mean), target)

    def test_forcing_a_last_ticket_is_biased(self):
        for cap in (1, 2, 3):
            law = {
                row: F(1 + (n == cap), 4**n)
                for n in range(1, cap + 1)
                for row in product(range(2), repeat=n)
            }
            self.assertEqual(sum(law.values()), 1)
            policy = value = F(0)
            for rows in product(law, repeat=2):
                p, v = binary(rows)
                mass = law[rows[0]] * law[rows[1]]
                policy += mass * p
                value += mass * v
            pure = sum(w for r, w in law.items() if len(set(r)) == 1)
            missing = pure / 4**cap
            self.assertEqual(policy, F(2, 3) - missing / 6)
            self.assertEqual(value, F(1, 3) - missing / 3)
            self.assertGreater(missing, 0)

    def test_replaying_one_list_biases_both_means(self):
        # A geometric list is pure low, pure high, or mixed with equal chances.
        terms = [binary((row,) * 4) for row in ((0,), (1,), (0, 1))]
        means = tuple(sum(t) / 3 for t in zip(*terms, strict=True))
        self.assertEqual(means, (F(5, 9), F(1, 9)))

    def test_shared_length_alone_introduces_bias(self):
        for n in (1, 2):
            rows = product(range(2), repeat=n)
            terms = [binary(packet) for packet in product(rows, repeat=4)]
            means = tuple(sum(t) / len(terms) for t in zip(*terms, strict=True))
            u = F(1, 2**n)
            loss = u**3 * (u / 2 - F(1, 6))
            self.assertEqual(means, (F(2, 3) - loss, F(1, 3) - 2 * loss))
        # Average over the shared geometric length, including the whole tail.
        loss = F(1, 2 * (2**5 - 1)) - F(1, 6 * (2**4 - 1))
        self.assertEqual(F(2, 3) - loss, F(923, 1395))
        self.assertEqual(F(1, 3) - 2 * loss, F(451, 1395))

    def test_signed_tail_and_correlated_folds(self):
        rows = ((0,) * 8, (1,), (1,), (1,))
        self.assertEqual(binary(rows), (F(9, 8), F(-3, 2)))
        # Two folds both err only when all four lists are pure on the same side.
        errors = [binary(((i,),) * 4) for i in range(2)]
        self.assertEqual(sum((p - F(2, 3)) ** 2 for p, _ in errors) / 81, F(1, 1458))
        self.assertEqual(sum((v - F(1, 3)) ** 2 for _, v in errors) / 81, F(20, 729))

    def test_beta_one_endpoints(self):
        scores = {0: (LOW, -1), 1: (HIGH, 1)}
        s = F(LOW, HIGH)
        for n, m in ((1, 0), (2, 0), (26, 0), (27, 0), (32_769, 32_768)):
            rows = ((0,) * n + (1,) * m, (1,), (1, 1), (1,))
            p, v = estimate((1, 1), LOW, HIGH, rows, scores)
            ratio = F(n, m + 1)
            self.assertEqual(p[1], (1 + ratio * (1 - s) + 6 / (1 + s)) / 8)
            self.assertEqual(v, (1 - 2 * s * ratio + 3 * (1 - s) / (1 + s)) / 4)
            if m == 0:
                self.assertEqual(p[0] < 0, n >= 2)
                self.assertEqual(v < -1, n >= 27)

    def test_equal_integer_factors_keep_distinct_returns(self):
        m, q = 2**24, F(1, 2**28)
        rows = ((0,), (1,), (1,), (1,))
        scores = {0: (m, -q), 1: (m, q)}
        p, v = estimate((1, 1), LOW, HIGH, rows, scores)
        self.assertEqual(p, (F(1, 2), F(1, 2)))
        self.assertEqual(v, q * (1 - 2 * F(m, HIGH)) / 4)

    def test_repeat_tickets_need_fresh_heights_and_order(self):
        answers = {0: (2, 0), 1: (1, -1)}
        a, b = (0, 0, 1), (1, 0, 0)
        self.assertEqual(winner(1, 3, a, answers), {0: F(3, 4), 1: F(1, 4)})
        self.assertEqual(winner(1, 3, b, answers), {0: 1})
        # One reused height gives action zero only one chance, as does deduplication.
        self.assertEqual(winner(1, 3, (0, 1), answers)[0], F(1, 2))
        left, right = (estimate((1, 1), 1, 3, (row, (1,)), answers) for row in (a, b))
        self.assertEqual(left, right)

    def test_long_lists(self):
        for n, m, q in ((65_537, LOW, -1), (257, 16_777_216, 0)):
            rows = ((0,) * n, (1,))
            scores = {0: (m, q), 1: (HIGH, 1)}
            p, v = estimate((1, 1), LOW, HIGH, rows, scores)
            f, x = F(HIGH - m, HIGH - LOW), F(m, HIGH)
            area = n if f == 1 else (1 - f**n) / (1 - f)
            self.assertEqual(p[1], F(1, 2) + (1 - x) * (area + 1) / 4)
            self.assertEqual(v, 1 - x * (1 - q) * area / 2)

    def test_invalid_packet(self):
        for prior, low, high in (((), 1, 2), ((0,), 1, 2), ((1,), 0, 2), ((1,), 1, 1)):
            with self.assertRaises(ValueError):
                estimate(prior, low, high, ((0,), (0,)), {0: (1, 0)})
        for rows in (((0,),), ((0,), ()), ((0,), (-1,)), ((0,), (1,))):
            with self.assertRaises(ValueError):
                estimate((1,), 1, 2, rows, {0: (1, 0)})
        for answer in ((0, 0), (3, 0), (1.0, 0), (1, 0.1)):
            with self.assertRaises(ValueError):
                estimate((1,), 1, 2, ((0,), (0,)), {0: answer})
