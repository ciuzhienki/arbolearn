"""Solve the original ticket process for each possible discovery order."""

import sys
import unittest
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# isort: split
from order import sequence


def solve(matrix):
    """Exact elimination for the two equations per transient state."""
    n = len(matrix)
    for i, pivot in enumerate(matrix):
        for row in matrix[i + 1 :]:
            if row[i]:
                scale = row[i] / pivot[i]
                for j in range(i, n + 1):
                    if pivot[j]:
                        row[j] -= scale * pivot[j]
    values = [F(0)] * n
    for i in reversed(range(n)):
        row = matrix[i]
        later = sum(row[j] * values[j] for j in range(i + 1, n) if row[j])
        values[i] = (row[-1] - later) / row[i]
    return values


def releases(prior, low, high, order, paid):
    """For each possible pilot, record what one outside occurrence would do."""
    table = {}
    for h in range(1, len(order) + 1):
        pilot = order[:h]
        b = sum(prior[i] for i in pilot)
        d = sum(prior) - b
        a = sum(prior[i] * paid[i][0] for i in pilot)
        base = sum(prior[i] * paid[i][0] * F(paid[i][1]) for i in pilot) / a
        table[h, None] = F(1), base
        g = d * high + b * low
        for j in range(h, len(order)):
            m, q = paid[order[j]]
            keep = F(g * (high - m), (a + d * high) * (high - low))
            share = F(g * m, high * (a + d * m))
            table[h, j] = keep, share * q + (1 - share) * base
    return table


def tickets(prior, low, high, k, order, paid):
    """Return the event probability and unnormalized payoff on that event."""
    d = len(order)
    table = releases(prior, low, high, order, paid)
    # A state tracks lists left, labels seen, pilot size, and pending outside occurrence.
    states = [(k, 0, 0, None)]
    for left in range(k, 1, -1):
        states.extend((left, m, 0, None) for m in range(1, d + 1))
    for h in range(1, d + 1):
        states.append((1, h, h, None))
        for m in range(h + 1, d + 1):
            states.extend((1, m, h, j) for j in range(h, m))

    index = {state: 2 * i for i, state in enumerate(states)}
    n = 2 * len(states)
    matrix = [[F(0)] * (n + 1) for _ in range(n)]
    total = sum(prior) * high
    for (left, seen, h, pending), i in index.items():
        prob, value = matrix[i], matrix[i + 1]
        prob[i] = value[i + 1] = F(1)
        # A new label out of order makes the target event impossible.
        for j in range(min(seen + 1, d)):
            after = max(seen, j + 1)
            last, keep, emit = pending, F(1), F(0)
            if left == 1 and j >= h:
                # Another outside ticket proves the pending one was nonterminal.
                if pending is not None:
                    keep, score = table[h, pending]
                    emit = (1 - keep) * score
                last = j
            for stop, width in enumerate((high - low, low)):
                mass = F(prior[order[j]] * width, total)
                if left == 1 and stop:
                    if after == d:
                        prob[-1] += mass
                        value[-1] += mass * (emit + keep * table[h, last][1])
                else:
                    pilot = after if left == 2 and stop else h
                    dest = index[left - stop, after, pilot, last]
                    prob[dest] -= mass
                    value[dest] -= mass * emit
                    value[dest + 1] -= mass * keep
    return solve(matrix)[:2]


class TicketTests(unittest.TestCase):
    def check_menu(self, prior, low, high, k, scores):
        chance = payoff = F(0)
        for d in range(1, len(prior) + 1):
            for order in permutations(range(len(prior)), d):
                with self.subTest(k=k, order=order):
                    paid = {i: scores[i] for i in order}
                    prob, joint = tickets(prior, low, high, k, order, paid)
                    actual, likelihood = sequence(
                        prior, low, high, k, order, paid, rational=True
                    )
                    self.assertGreater(prob, 0)
                    self.assertIsInstance(likelihood, F)
                    self.assertIsInstance(actual, F)
                    self.assertEqual(likelihood, prob)
                    self.assertEqual(actual, joint / prob)
                    self.assertGreaterEqual(actual, min(q for _, q in paid.values()))
                    self.assertLessEqual(actual, max(q for _, q in paid.values()))
                    chance += prob
                    payoff += joint
        weights = [p * m for p, (m, _) in zip(prior, scores, strict=True)]
        mean = sum(F(w, sum(weights)) * scores[i][1] for i, w in enumerate(weights))
        self.assertEqual(chance, 1)
        self.assertEqual(payoff, mean)

    def test_all_discovery_orders(self):
        self.check_menu((3,), 1, 4, 5, ((2, F(-1, 7)),))
        self.check_menu(
            (2, 7, 3, 11), 2, 9, 4, ((2, -1), (9, 1), (3, F(-1, 3)), (3, 0))
        )
        self.check_menu(
            (1, 7, 101),
            6_171_993,
            45_605_201,
            2,
            ((6_171_993, -1), (16_777_216, 0), (45_605_201, 1)),
        )

    def test_full_retention_and_immediate_release(self):
        for m in (1, 5):
            self.check_menu((1, 2, 4), 1, 5, 3, ((m, -1), (m, F(2, 5)), (m, 1)))

    def test_rare_stops_and_rare_continuations(self):
        for low in (1, 999_999):
            self.check_menu((10**12, 1), low, 10**6, 2, ((low, -1), (10**6, 1)))


if __name__ == "__main__":
    unittest.main()
