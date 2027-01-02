"""Enumerate action tickets independently of the two-gate formulas."""

import unittest
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product

from proof import Choice, given_counts, hit, probabilities
from screen import Step, best, calls, development, reduce_paths


@cache
def events(n, systematic):
    """Enumerate independent tickets or all equally likely offsets and lane orders."""
    if systematic:
        tickets = (
            order
            for i in range(6)
            for order in permutations(
                [(12 * j + 2 * i + 1) // (2 * n) for j in range(n)]
            )
        )
    else:
        tickets = product(range(6), repeat=n)
    # One particular action matches. The other five have identical rewards and transitions.
    counts = Counter(tuple(int(a == 0) for a in row) for row in tickets)
    return [(row, F(k, counts.total())) for row, k in counts.items()]


def path(arm, cost, first, second):
    key = [(arm, i) for i in range(5)]
    return (
        Step(None, arm, cost, key[0]),
        Step(key[0], first[0], first[1], key[1]),
        Step(key[1], second[0], second[1], key[2]),
        Step(key[2], 0, 0, key[3]),
        Step(key[3], 0, 0, key[4]),
    )


def enumerate_choices(a, b, systematic):
    # The remaining four actions never beat arm zero. Equal safe choices give the same return.
    totals = [[F(0)] * 4 for _ in range(2)]
    for (x, p), (y, q), (z, r) in product(
        events(a, systematic), events(b, systematic), events(b, systematic)
    ):
        for trap, loss in enumerate((40, 70)):
            paths = [
                path(0, 0 if trap else -30, (i, -55 * trap * (1 - i)), (0, 0))
                for i in x
            ]
            paths.extend(
                path(1, -40 * trap, (j, loss * (j - 1)), (k, loss * (k - 1)))
                for j, k in zip(y, z, strict=True)
            )
            scores = reduce_paths(paths)
            choices = (
                best(scores.mean),
                best(scores.path),
                scores.graph_winner,
                scores.certified(0),
            )
            for i, value in enumerate(choices):
                totals[trap][i] += p * q * r * value
    return tuple(Choice(*row) for row in totals)


class Splice(unittest.TestCase):
    def test_ticket_and_path_enumeration(self):
        for a, b, systematic in product((2, 3), (2, 3), (False, True)):
            self.assertEqual(
                enumerate_choices(a, b, systematic), given_counts(a, b, systematic)
            )

    def test_extra_trials(self):
        for n, cover in product((14, 16), (False, True)):
            assignments = list(combinations(range(6), n - 12))
            rows = [
                given_counts(2 + (0 in a), 2 + (1 in a), cover) for a in assignments
            ]
            average = tuple(
                Choice(*(sum(row[k][j] for row in rows) / len(rows) for j in range(4)))
                for k in (0, 1)
            )
            self.assertEqual(average, probabilities(n, cover))
        self.assertEqual(
            probabilities(16, True),
            (
                Choice(0, F(2, 27), F(11, 54), F(11, 54)),
                Choice(0, F(67, 1620), F(37, 324), 0),
            ),
        )

    def test_terminal_reward_tie(self):
        scores = reduce_paths(
            [
                [Step(0, 0, 0, 1), Step(1, 0, -5, 2)],
                [Step(0, 1, 0, 1), Step(1, 1, 0, 2)],
            ]
        )
        self.assertFalse(scores.strict)
        self.assertEqual(scores.path, (-5, 0))
        self.assertEqual(scores.graph, (0, 0))
        self.assertEqual((scores.graph_winner, best(scores.graph)), (1, 0))
        with self.assertRaises(ValueError):
            scores.certified(-1)

    def test_strict_gain_can_keep_the_original_winner(self):
        # Two better paths now tie. A third root action still wins on mean.
        scores = reduce_paths(
            [
                [Step(0, 0, 0, 1), Step(1, 0, 0, 2), Step(2, 0, -5, 3)],
                [Step(0, 1, 0, 1), Step(1, 1, -3, 2), Step(2, 1, 0, 3)],
                [Step(0, 1, 0, 1), Step(1, 2, -11, 2), Step(2, 1, 0, 3)],
                [Step(0, 2, -4, 4), Step(4, 0, 0, 5), Step(5, 0, 0, 3)],
            ]
        )
        self.assertTrue(scores.strict)
        self.assertEqual(scores.path, (-5, -3, -4))
        self.assertEqual(scores.graph, (0, 0, -4))
        self.assertEqual((best(scores.mean), best(scores.graph)), (2, 0))
        self.assertEqual((scores.graph_winner, scores.certified(0)), (1, 1))

    def test_supported_counts(self):
        self.assertEqual(hit(6, True), 1)
        with self.assertRaises(ValueError):
            hit(7, True)
        for a, b in ((2, 1), (4, 2), (2, 7), (2.0, 2)):
            for systematic in (False, True):
                with self.assertRaises(ValueError):
                    given_counts(a, b, systematic)

    def test_strict_new_path(self):
        scores = reduce_paths(
            [
                path(0, -30, (0, 0), (0, 0)),
                path(1, 0, (1, 0), (0, -40)),
                path(1, 0, (0, -40), (1, 0)),
            ]
        )
        self.assertTrue(scores.strict)
        self.assertEqual(
            (best(scores.mean), best(scores.path), scores.graph_winner), (0, 0, 1)
        )
        self.assertEqual(scores.certified(0), 1)
        self.assertEqual(scores.candidates(), {0, 1})
        # If the planning model misses an extra cost of 80, the same observation reverses the winner.
        for truth, gain in [((-30, 0), 30), ((-30, -80), -50)]:
            change = truth[scores.certified(0)] - truth[best(scores.mean)]
            self.assertEqual(change, gain)

    def test_inconsistent_model(self):
        with self.assertRaises(ValueError):
            reduce_paths([[Step(0, 0, 0, 1)], [Step(0, 0, 1, 1)]])
        with self.assertRaises(ValueError):
            reduce_paths([[Step(0, 0, 0, 1), Step(2, 0, 0, 3)]])

        for paths in (
            [[Step(0, 0, True, 1)]],
            [[Step(0, 0, 0.0, 1)]],
            [[Step(0, 1, 0, 1)]],
            [[Step(0, 0, 0, 1)], [Step(0, 1, 0, 1), Step(1, 0, 0, 2)]],
        ):
            with self.assertRaises(ValueError):
                reduce_paths(paths)

    def test_costs_and_bound(self):
        self.assertEqual(calls(14), (70, 71))
        self.assertEqual(calls(16), (70, 71))
        self.assertEqual(development(), (416, 892, 656))


if __name__ == "__main__":
    unittest.main()
