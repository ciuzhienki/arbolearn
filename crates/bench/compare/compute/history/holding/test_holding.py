"""Small synthetic tests do not need a benchmark run or a saved history."""

import unittest
from fractions import Fraction as F
from unittest.mock import patch

import review
from operator_q import backup, model, normalized, priorities, row, solve, sweep
from proof import biased, chain, compensated, delay
from screen import (
    MAX_REGRET,
    affordable,
    costs,
    gate,
    policy_iteration,
    settle,
    structural,
)


def synthetic():
    # The last action earns a signed reward even on a return to the same state.
    return model(
        [
            (
                (0, 1),
                {0: [(0, F(1, 4), True)], 1: [(1, 0, False), (0, F(1, 8), False)]},
            ),
            ((0, 1), {0: [(0, F(1, 2), False)], 1: [(1, F(-1, 8), False)]}),
        ],
        F(1, 2),
    )


class Checks(unittest.TestCase):
    def test_discount_and_labels(self):
        n, m, base, slow = compensated()
        self.assertEqual((n, m), (3, 51))
        self.assertEqual(base, slow)
        terminal = row(0, [(0, 1, True)])
        self.assertEqual(terminal.d, 0)
        self.assertEqual(terminal.repeat([34]), 1)
        held = row(0, [(0, -2, False), (0, 1, False)], F(7, 8))
        self.assertEqual(held.repeat([46]), -4)

    def test_unobserved_actions_and_identity(self):
        with self.assertRaises(ValueError):
            row(0, [])
        with self.assertRaises(ValueError):
            row(0, [(1, True, False)])
        with self.assertRaises(ValueError):
            row(-1, [(1, 0, False)])
        with self.assertRaises(ValueError):
            row(0, [(0, 0, False)], F(1))
        with self.assertRaises(ValueError):
            model([((0, 1), {0: [(0, 0, False)]})])
        with self.assertRaises(ValueError):
            model([((0, 0), {0: [(0, 0, False)]})])
        with self.assertRaises(ValueError):
            model([((0,), {0: [(1, 1, False)]})])
        with self.assertRaises(ValueError):
            solve(synthetic(), [0, -1])

    def test_value_and_suboptimal_scores(self):
        graph = synthetic()
        value, checks = policy_iteration(graph, lambda p: solve(graph, p))
        self.assertGreater(checks, 0)
        self.assertEqual(value, (F(3, 10), F(13, 20)))
        for name in ("D", "R", "forward", "reverse"):
            self.assertEqual(sweep(graph, value, name)[0], value)
        one = backup(1, graph[1], value, False)
        repeat = backup(1, graph[1], value, True)
        self.assertEqual(one[0], repeat[0])
        self.assertEqual(one[1], F(1, 5))
        self.assertEqual(repeat[1], F(-1, 4))

    def test_complete_set_of_winners(self):
        self.assertEqual(
            priorities(((0, 1), (), (1,)), [(1, 0), (0, 1)]), ((1, -1, 1), (0, -1, 1))
        )
        for p, steps in ((F(0), 6), (F(7, 8), 27), (F(15, 16), 97)):
            plain, fast = chain(p)
            self.assertEqual((plain[2], fast[2]), (steps, 6))

    def test_in_place_order(self):
        graph = synthetic()
        v = (F(0), F(0))
        front = sweep(graph, v, "forward")
        back = sweep(graph, v, "reverse")
        self.assertEqual(front[0], (F(1, 4), F(5, 8)))
        self.assertEqual(back[0], (F(1, 4), F(1, 2)))
        self.assertEqual(sweep(graph, v, "R", normalized(graph)), sweep(graph, v, "R"))
        with self.assertRaises(ValueError):
            sweep(graph, v, "R", graph)

    def test_small_bank_reversal(self):
        self.assertEqual(
            biased(1), (1, F(81, 50), F(81, 50), F(4, 5), F(43, 50), F(4, 5))
        )
        _, macro, normal, err, direct, wrong = biased(8)
        self.assertEqual(direct, F(43, 50))
        self.assertEqual(wrong, err)
        self.assertEqual([r[1] for r in delay()], [2, 12])
        self.assertLess(macro, 1)
        self.assertGreater(normal, 1)
        self.assertEqual(err, F(4, 5) ** 8)

    def test_cost_and_gate(self):
        g = synthetic()
        self.assertTrue(affordable(4, 5))
        self.assertFalse(affordable(4000001, 5000000))
        self.assertEqual(structural(g), (2, 4, 5, 2, 2, 1, 1))
        self.assertEqual(costs(g, "D", 2), (12, 8, 5, 12, 8, 53, 37, 53, 37))
        self.assertEqual(costs(g, "R", 2), (12, 6, 9, 24, 14, 57, 33, 93, 55))
        ready = [(F(0),)] * 64
        self.assertEqual(settle([(MAX_REGRET,), (F(1),), *ready]), 3)
        self.assertIsNone(settle([*ready, (F(1),)]))
        base = [(F(1),)] * 16 + ready[16:]
        self.assertEqual(gate(g, base, ready)[-1], 1)
        self.assertEqual(gate(g, base, base)[-1], 0)
        single = [(F(1),)] + ready[1:]
        self.assertEqual(gate(g, single, ready)[2], 0)
        threshold = [(F(1, 100),)] * 64
        self.assertEqual(gate(g, threshold, ready)[2], 0)
        absent = [(F(1),)] * 64
        self.assertEqual(gate(g, absent, ready)[-1], 0)
        self.assertEqual(gate(g, ready, absent)[-1], 0)
        late = ready.copy()
        late[50] = (F(1, 20),)
        self.assertEqual(gate(g, base, late)[-2], 1)
        late[50] = (F(1, 10),)
        self.assertEqual(gate(g, base, late)[-2:], (0, 0))

    def test_lock_rejects_drift(self):
        review.locked()
        with (
            patch.object(review, "sources", return_value="new"),
            self.assertRaises(ValueError),
        ):
            review.locked()


if __name__ == "__main__":
    unittest.main()
