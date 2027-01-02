"""Partial chance nodes and actor decisions on the same saved tree."""

import os
import unittest

from arbolearn_native import Table, TreeRule

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


def game():
    def row(player, value, *edges, chance=False):
        return {
            "player": player,
            "chance": chance,
            "value": value,
            "legal": [e is not None for e in edges],
            "priors": [e[0] if e else 0.0 for e in edges],
            "child": [e[1] if e else 0 for e in edges],
            "reward": [e[2] if e else [0.0, 0.0] for e in edges],
            "discount": [e[3] if e else 0.0 for e in edges],
        }

    end = (1.0, 3, [8.0, -6.0], 1.0)
    return [
        row(0, [0.0, 0.0], (1.0, 1, [2.0, -1.0], 0.5), None, None),
        row(
            0,
            [2.5, 1.25],
            (7.0, 2, [1.0, 2.0], 0.5),
            (1.0, 3, [-1.0, 3.0], 0.0),
            (0.0, 3, [77.0, -77.0], 0.0),
            chance=True,
        ),
        row(1, [4.0, -2.0], end, end, None),
        row(0, [0.0, 0.0], None, None, None),
    ]


class Completion(unittest.TestCase):
    def test_saved_labels_are_independent_of_later_backups(self):
        gpu = 0 if TEST_CUDA else None
        trees = Table(game(), cuda=gpu).search(
            [0] * 4,
            budget=48,
            row_budgets=[1, 2, 3, 48],
            search_single_action=True,
            retain_tree=True,
            rule="uct",
            c=3.0,
            candidates=0,
        )
        original = trees.result()
        first = TreeRule(empirical_horizon=1)
        self.assertEqual(trees.targets(interior=first).value, [[3.25, -0.375]] * 4)
        self.assertEqual(trees.revalue(**first).values(), [3.25] * 4)
        for options in [{"argmax": True}, {"elite": 2}, {"trace_decay": 0.5}]:
            rule = TreeRule(horizon=1, **options)
            self.assertEqual(trees.revalue(**rule).values(), [3.25] * 4)
            self.assertEqual(
                trees.targets(interior=rule), trees.targets(interior=first)
            )
        self.assertEqual(
            trees.revalue(horizon=2**32 - 1).values(), trees.revalue().values()
        )
        with self.assertRaises(ValueError):
            trees.revalue(horizon=2, empirical_horizon=1)
        mid = TreeRule(empirical_horizon=2)
        targets = trees.targets(interior=mid)
        self.assertEqual(targets.value[1], [3.375, -0.4375])
        self.assertEqual(targets, trees.decisions(interior=mid).targets())
        for extra in [
            {"keep_prediction": True},
            {"complete_chance": True},
            {"prior_coverage": True},
            {"trace_decay": 0.2},
            {"argmax": True},
        ]:
            with self.assertRaises(ValueError):
                trees.targets(interior={**first, **extra})
        for n in [0, -1, 2**32]:
            with self.assertRaises(ValueError):
                trees.revalue(horizon=n)
            with self.assertRaises(ValueError):
                trees.revalue(empirical_horizon=n)
        for n in [1.5, False]:
            with self.assertRaises(TypeError):
                trees.revalue(horizon=n)
            with self.assertRaises(TypeError):
                trees.revalue(empirical_horizon=n)
        frozen = trees.decisions()
        predicted = TreeRule(complete_chance=True, keep_prediction=True)
        both = trees.decisions(interior=predicted)
        expected = [[3.25, -0.375]] * 3 + [[4.125, -1.25]]
        self.assertEqual(trees.targets(interior=predicted).value, expected)
        self.assertEqual(trees.revalue(**predicted).values(), [x[0] for x in expected])
        self.assertEqual(
            trees.revalue(player=1, complete_chance=True).values(),
            [-0.375, -0.375, -1.25, -1.25],
        )
        self.assertEqual(
            trees.targets(interior={"keep_prediction": True}).value[2], [3.5, -0.5]
        )
        self.assertEqual(
            trees.targets().value,
            [[3.25, -0.375], [3.5, -0.5], [4.5, -1.5], [4.125, -1.25]],
        )
        for weight in [0.0, 0.25, 1.0, 0.5, 0.0]:
            rule = TreeRule(complete_chance=True, trace_decay=weight)
            mixed = [[3.25, -0.375]] * 2 + [
                [3.25 + 0.875 * weight, -0.375 - 0.875 * weight]
            ] * 2
            self.assertEqual(trees.targets(interior=rule).value, mixed)
            self.assertEqual(
                trees.revalue(player=1, **rule).values(), [v[1] for v in mixed]
            )
            self.assertEqual(trees.decisions(interior=rule).targets().value, mixed)
            rule["prior_coverage"] = True
            mixed[2] = [3.25 + 0.4375 * weight, -0.375 - 0.4375 * weight]
            self.assertEqual(trees.targets(interior=rule).value, mixed)
            self.assertEqual(
                trees.revalue(player=0, **rule).values(), [v[0] for v in mixed]
            )
            self.assertEqual(trees.decisions(interior=rule).targets().value, mixed)
        for weight in [-0.1, 1.01, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                trees.targets(interior={"trace_decay": weight})
        self.assertEqual(trees.result(), original)
        self.assertEqual(frozen.targets(), trees.targets())
        self.assertEqual(both.targets().value, expected)
        for options in [
            {"complete_chance": 1},
            {"keep_prediction": "yes"},
            {"prior_coverage": 1},
        ]:
            with self.assertRaises(TypeError):
                trees.targets(interior=options)
            with self.assertRaises(TypeError):
                trees.revalue(**options)
        with self.assertRaises(TypeError):
            trees.decisions(root=predicted)
