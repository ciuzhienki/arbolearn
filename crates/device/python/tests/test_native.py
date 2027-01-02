"""Exercise the installed extension with only the standard library."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from arbolearn_native import Result, Table, cuda_count

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


def row():
    return {
        "player": 0,
        "legal": [True, False, True],
        "value": [0.5],
        "priors": [1.0, 0.0, 1.0],
        "child": [1, -1, 2],
        "reward": [[0.0], [0.0], [0.5]],
        "discount": [0.5, 0.0, 1.0],
    }


def game():
    return [
        row(),
        dict(row(), value=[4.0], legal=[False] * 3),
        dict(row(), value=[0.0], legal=[False] * 3),
    ]


class Native(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None
        if self.cuda is not None:
            self.assertGreater(cuda_count(), 0)
        self.table = Table(game(), cuda=self.cuda)

    def test_actions_only_keeps_masks_forced_moves_and_missing_decisions(self):
        states = [0, 1, 0, 2, 0, 0]
        options = {
            "budget": 12,
            "row_budgets": [0, 0, 9, 3, 1, 12],
            "exclude": [[False] * 3] * 4 + [[True] * 3, [True, False, False]],
        }
        expected = self.table.search(states, **options).action
        self.assertEqual(expected[3:], [-1, -1, 2])
        actual = self.table.search(states, actions_only=True, **options)
        self.assertEqual(actual, expected)
        for conflict in ({"retain_tree": True}, {"targets_for": 0}):
            with self.assertRaisesRegex(ValueError, "actions_only"):
                self.table.search(states, actions_only=True, **options, **conflict)
        with self.assertRaises(TypeError):
            self.table.search(states, actions_only=1, **options)

    def test_cuda_batch_limit_requires_device_search_and_transient_trees(self):
        for limit in (0, -1, True, 2.5):
            with self.assertRaisesRegex((TypeError, ValueError), "cuda_batch_limit"):
                self.table.search([0], budget=3, cuda_batch_limit=limit)
        with self.assertRaisesRegex(ValueError, "retain complete trees"):
            self.table.search([0], budget=3, cuda_batch_limit=1, retain_tree=True)
        cpu = Table(game())
        for extra in ({"targets_for": 0}, {}):
            with self.assertRaisesRegex(ValueError, "CUDA model"):
                cpu.search([0], budget=3, cuda_batch_limit=1, **extra)

    def test_bounded_snapshots_keep_noise_and_errors_for_both_precisions(self):
        if self.cuda is None:
            self.skipTest("needs CUDA")
        states = [0] * 17
        options = {
            "budget": 7,
            "row_budgets": [i % 7 + 1 for i in range(17)],
            "seed": 23,
            "exclude": [[i % 3 == 0, False, False] for i in range(17)],
            "gumbel_scale": 1.2,
            "search_single_action": True,
            "targets_for": 0,
        }
        for table in (self.table, self.table.to_f32(compensated=True)):
            reference = table.search(states, **options)
            for n in (1, 6, 18):
                blocked = table.search(states, cuda_batch_limit=n, **options)
                self.assertEqual(blocked.targets(), reference.targets())
                self.assertEqual(
                    blocked.values(use_visits=True), reference.values(use_visits=True)
                )
                with self.assertRaisesRegex(ValueError, "root 15"):
                    table.search(states[:15] + [1, 0], cuda_batch_limit=n, **options)

    def test_cuda_batch_limit_keeps_masks_row_budgets_and_shared_noise(self):
        if self.cuda is None:
            self.skipTest("needs CUDA")
        states = [0, 0, 1, 2, 0, 0, 0] * 5
        opts = {
            "budget": 11,
            "gumbel_scale": 2.0,
            "seed": 81,
            "row_budgets": [1, 7, 0, 4, 3, 6, 9] * 5,
            "exclude": [[i % 5 == 0, False, i % 7 == 0] for i in range(len(states))],
        }
        reference = self.table.search(states, **opts)
        for n in (1, 8, 35, 10**30):
            bounded = dict(opts, cuda_batch_limit=n)
            self.assertEqual(self.table.search(states, **bounded), reference)
            self.assertEqual(
                self.table.search(states, actions_only=True, **bounded),
                reference.action,
            )
        try:
            import numpy as np
        except ImportError:
            return
        actual = self.table.search(states, arrays=True, cuda_batch_limit=8, **opts)
        for item, expected in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(item, expected)

    def test_search_snapshot_uses_only_visited_slots_and_owns_the_results(self):
        settings = {
            "budget": 8,
            "exclude": [[False] * 3, [True, False, False]],
            "search_single_action": True,
        }
        full = self.table.search([0, 0], **settings)
        batch = self.table.search([0, 0], targets_for=0, **settings)
        self.assertEqual(batch.shape, (2, 3))
        self.table.search([0], budget=1)
        del self.table
        actual = batch.targets(use_visits=True)
        for row, counts in enumerate(full.visits):
            probabilities = [n / sum(counts) for n in counts]
            self.assertEqual(actual.policy[row], probabilities)
            expected = sum(
                p * q[0] for p, q in zip(probabilities, full.qvalues[row], strict=True)
            )
            self.assertAlmostEqual(expected, actual.value[row])
        self.assertEqual(batch.targets().policy, [[1, 0, 0], [0, 0, 1]])
        self.assertEqual(batch.values(epsilon=1)[1], actual.value[1])
        with self.assertRaises(ValueError):
            batch.values(elite=2)
        traces = batch.traces([[1.0], [3.0]], [[1.0], [0.0]], [[0]])
        self.assertEqual(traces.run(), [[4.0], [3.0]])
        with self.assertRaisesRegex(ValueError, "row 0"):
            batch.traces([[1.0], [3.0]], [[1.0], [0.0]], [[1]])

    def test_snapshot_requires_a_player_and_visited_actions(self):
        for patch in [
            {"targets_for": -1},
            {"targets_for": 1},
            {"targets_for": True},
            {"arrays": True},
            {"row_budgets": [0]},
            {"exclude": [[True, False, False]]},
        ]:
            with self.subTest(patch=patch), self.assertRaises((ValueError, TypeError)):
                self.table.search([0], budget=4, **({"targets_for": 0} | patch))
        with self.assertRaisesRegex(ValueError, r"root 1"):
            self.table.search([0, 1], budget=4, targets_for=0)

    def test_reconsider_tied_finalists(self):
        import math

        root = dict(
            row(),
            legal=[True] * 3,
            priors=[1, math.exp(-2.8), 1],
            child=[1, 2, 3],
            reward=[[0.0]] * 3,
            discount=[1.0] * 3,
        )
        leaves = [
            dict(root, legal=[True, False, False], value=[v], child=[4, -1, -1])
            for v in [1, 0.5, 0]
        ]
        end = dict(root, legal=[False] * 3, value=[0.0])
        table = Table([root, *leaves, end], cuda=self.cuda)
        options = {"budget": 5, "transform": "gumbel"}
        self.assertEqual(table.search([0], **options).visits, [[2, 1, 2]])
        self.assertEqual(
            table.search([0], reconsider=True, **options).visits, [[2, 2, 1]]
        )
        for bad in [{"candidates": 0, "reconsider": True}, {"reconsider": 1}]:
            with self.assertRaises(ValueError):
                table.search([0], **options, **bad)

    def test_lookahead_temperature_uses_fixed_child_values(self):
        import math

        table = Table(game(), cuda=self.cuda, lookahead=0.75)
        result = table.search([0], budget=0)
        self.assertEqual(result.action, [0])
        self.assertAlmostEqual(result.improved[0][0], 1 / (1 + math.exp(-2.0)))
        self.assertEqual(result.improved[0][1], 0.0)
        for temperature in (0.0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                Table(game(), cuda=self.cuda, lookahead=temperature)

    def test_potential_preserves_fixed_path_choices_and_shifts_both_players(self):
        rows = [
            dict(row(), child=[1, -1, 3]),
            dict(row(), child=[2, -1, 3], chance=True),
            dict(row(), child=[3, -1, 3], player=1),
            game()[1],
        ]
        for state in rows:
            state["value"].append(-state["value"][0])
            for r in state["reward"]:
                r.append(-r[0])
        phi = [[-1, 0.25], [4, -6], [0, 2], [0, 0]]
        model = Table(rows, cuda=self.cuda, lookahead=0.75)
        columns = {field: [r[field] for r in rows] for field in rows[0]}
        shifted = Table.from_columns(
            **columns,
            chance=[False, True, False, False],
            cuda=self.cuda,
            lookahead=0.75,
            potential=phi,
        )
        for options in [
            {"budget": 0},
            {"budget": 4, "max_depth": 1},
            {"budget": 19, "trace_decay": 0.5},
            {"budget": 32},
        ]:
            a = model.search(range(4), **options)
            b = shifted.search(range(4), **options)
            self.assertEqual(a.action, b.action)
            self.assertEqual(a.visits, b.visits)
            for i, state in enumerate(rows):
                for p, offset in enumerate(phi[i]):
                    self.assertAlmostEqual(a.value[i][p] - offset, b.value[i][p])
                    self.assertAlmostEqual(
                        a.policy_value[i][p] - offset, b.policy_value[i][p]
                    )
                    for j, legal in enumerate(state["legal"]):
                        expected = a.qvalues[i][j][p] - offset if legal else 0
                        self.assertAlmostEqual(expected, b.qvalues[i][j][p])
        for invalid in [phi[:3], [*phi[:3], [1, 0]], [[float("inf"), 0], *phi[1:]]]:
            with self.assertRaises(ValueError):
                Table(rows, potential=invalid)

    def test_readonly_array_views_match_lists_and_outlive_the_table(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        from arbolearn_native import ArrayResult

        options = {
            "budget": 32,
            "row_budgets": [32, 12, 0, 9],
            "row_seeds": [9, 2, 1, 0],
            "exclude": [[False, False, False]] * 3 + [[True, False, False]],
        }
        for players in [1, 3]:
            data = game()
            for r in data:
                r["player"] = players - 1
                r["value"] = [r["value"][0] + i for i in range(players)]
                r["reward"] = [[v[0] - i for i in range(players)] for v in r["reward"]]
            table = Table(data, cuda=self.cuda)
            states = [0, 1, 2, 0]
            expected = table.search(states, **options)
            actual = table.search(np.array(states), **options, arrays=True)
            actions = table.search(states, actions_only=True, arrays=True, **options)
            del table
            self.assertFalse(actions.flags.writeable)
            self.assertEqual(actions.dtype, np.int64)
            self.assertEqual(actions.tolist(), expected.action)
            self.assertIsInstance(actual, ArrayResult)
            self.assertEqual(actual.action.dtype, np.int64)
            self.assertEqual(actual.visits.dtype, np.uint32)
            for field, a, b in zip(actual._fields, expected, actual, strict=True):
                self.assertFalse(b.flags.writeable)
                if field not in {"action", "visits"}:
                    self.assertEqual(b.dtype, np.float64)
                np.testing.assert_array_equal(b, a)

    def test_frozen_policy_value_uses_only_legal_logits(self):
        rows = game()
        weights = {
            "inputs": 1,
            "hidden": 1,
            "outputs": 4,
            "data": [1, 0, 1, 0, 2, 3, -1, 1e6, -2, 1],
        }
        features = [[2], [0], [0]]
        columns = {field: [r[field] for r in rows] for field in rows[0]}
        table = Table.from_columns(
            **columns, features=features, weights=weights, cuda=self.cuda
        )
        estimate = table.search([0, 1, 2], budget=0)
        self.assertEqual(estimate.value, [[7.0], [4.0], [0.0]])
        self.assertEqual(estimate.action, [2, -1, -1])
        self.assertEqual(estimate.improved[0][1], 0.0)
        self.assertAlmostEqual(estimate.improved[0][2], 0.7310585786300049)
        result = table.search([0], budget=32)
        self.assertEqual(result.qvalues, [[[2.0], [0.0], [0.5]]])
        for patch in [
            {"inputs": 0},
            {"hidden": 2},
            {"outputs": 3},
            {"data": [1.0]},
            {"data": [float("inf")] * 10},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                Table(rows, features=features, weights=weights | patch)
        for patch in [
            {"weights": weights},
            {"features": features},
            {"weights": weights, "features": [[2]]},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                Table(rows, **patch)

    def test_columns_masks_and_row_budgets(self):
        rows = game()
        table = Table.from_columns(
            **{field: [r[field] for r in rows] for field in rows[0]}, cuda=self.cuda
        )
        options = {
            "budget": 12,
            "row_budgets": [200, 3, 5, -10, 8, 2],
            "exclude": [
                [False] * 3,
                [True, False, False],
                [False] * 3,
                [False] * 3,
                [True] * 3,
                [False] * 3,
            ],
        }
        states = [0, 0, 1, 0, 0, 2]
        result = table.search(states, **options)
        self.assertIsInstance(result, Result)
        self.assertEqual(result, self.table.search(states, **options))
        self.assertEqual(result.action[:3], [0, 2, -1])
        self.assertEqual(result.action[4:], [-1, -1])
        self.assertEqual([sum(v) for v in result.visits], [12, 0, 0, 0, 0, 0])
        self.assertEqual(result.qvalues[0], [[2.0], [0.0], [0.5]])
        self.assertEqual(result.improved[1], [0.0, 0.0, 1.0])
        self.assertEqual(result.policy_value[2], [4.0])
        self.assertEqual(result.policy_value[4], [0.5])

    def test_forced_move_updates_only_the_value_and_visits(self):
        options = {
            "budget": 16,
            "row_budgets": [16, 7, 0, 12],
            "exclude": [[False, False, True]] * 3 + [[True] * 3],
        }
        states = [0] * 4
        shortcut = self.table.search(states, **options)
        teacher = self.table.search(states, search_single_action=True, **options)
        self.assertEqual(shortcut.action, teacher.action)
        self.assertEqual(shortcut.improved, teacher.improved)
        self.assertEqual(shortcut.policy_value, [[0.5]] * 4)
        self.assertEqual(teacher.policy_value, [[2.0], [2.0], [0.5], [0.5]])
        self.assertEqual(teacher.visits, [[n, 0, 0] for n in (16, 7, 0, 0)])

    def test_concurrent_fresh_trees(self):
        def run(i):
            return self.table.search([0] * 8, budget=12, seed=i, gumbel_scale=1.0)

        seeds = [7, 17, 73, 91, 37, 73, 91]
        reference = list(map(run, seeds))
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(list(pool.map(run, seeds)), reference)

    def test_parallel_order_and_seeds(self):
        parallel = Table.from_columns(
            **{field: [r[field] for r in game()] for field in row()}, workers=4
        )
        states = [0, 0, 1, 0, 2] * 11
        options = {
            "budget": 23,
            "row_budgets": list(range(len(states))),
            "candidates": None,
            "gumbel_scale": 1.0,
            "seed": 383,
        }
        self.assertEqual(
            parallel.search(states, **options), Table(game()).search(states, **options)
        )
        for workers in (0, -1):
            with self.assertRaises(ValueError):
                Table(game(), workers=workers)
        with self.assertRaises(ValueError):
            Table(game(), workers=2, cuda=0)
        with self.assertRaises(TypeError):
            Table(game(), workers=True)

    def test_replay_draws_survive_reordering(self):
        seeds = [17, 13, 791, 91, 5, 32, 0, 711, 13, 2**64 - 1]
        states = [0] * len(seeds)
        options = {"budget": 5, "gumbel_scale": 4.0}
        expected = self.table.search(states, row_seeds=seeds, **options)
        reverse = self.table.search(states, row_seeds=seeds[::-1], seed=107, **options)
        self.assertEqual(expected, Result(*(column[::-1] for column in reverse)))
        for i, seed in enumerate(seeds):
            self.assertEqual(
                self.table.search([0], seed=seed, **options),
                Result(*([column[i]] for column in expected)),
            )

    def test_chance_and_depth(self):
        root = dict(row(), chance=True, priors=[1, 0, 3])
        model = Table([root, *game()[1:]], cuda=self.cuda)
        result = model.search([0], budget=4, max_depth=1)
        self.assertEqual(result.action, [-1])
        self.assertEqual(sum(result.visits[0]), 4)
        self.assertEqual(result.improved, [[0.25, 0.0, 0.75]])
        self.assertEqual(result.qvalues, [[[2.0], [0.0], [0.5]]])

    def test_chance_centering_uses_outcomes_in_each_player_coordinate(self):
        root = dict(row(), chance=True, priors=[1, 0, 3])
        rows = [root, *game()[1:]]
        for state in rows:
            state["value"].append(-2 * state["value"][0])
            for reward in state["reward"]:
                reward.append(-2 * reward[0])
        # The supplied afterstate evaluation differs from the outcomes' mean.
        original = Table(rows, cuda=self.cuda)
        columns = {key: [r.get(key, False) for r in rows] for key in root}
        model = Table.from_columns(**columns, center_chance=True, cuda=self.cuda)
        self.assertEqual(model.search([0], budget=0), original.search([0], budget=0))
        partial = model.search([0], budget=1)
        self.assertEqual(partial.qvalues[0][2], [0.875, -1.75])
        complete = model.search([0], budget=8)
        self.assertEqual(complete.qvalues[0][0], [0.875, -1.75])
        self.assertEqual(complete.qvalues[0][1], [0.0, 0.0])
        self.assertEqual(complete.value, original.search([0], budget=8).value)
        self.assertEqual(
            Table(game(), center_chance=True).search([0], budget=4),
            Table(game()).search([0], budget=4),
        )

    def test_invalid_model(self):
        for patch in (
            {"player": 1},
            {"chance": 1},
            {"priors": [-1, 0, 2]},
            {"child": [9, 0, 0]},
            {"reward": [[0.0], [], [1.0]]},
            {"legal": [1, 0, 1]},
            {"value": [float("nan")]},
            {"discount": [1, 0]},
        ):
            with self.subTest(patch=patch), self.assertRaises((TypeError, ValueError)):
                Table([dict(row(), **patch), *game()[1:]])
        with self.assertRaises(ValueError):
            Table(game(), cuda=cuda_count())
        with self.assertRaises(ValueError):
            Table([])
        with self.assertRaises(ValueError):
            Table.from_columns(
                **{field: [r[field] for r in game()] for field in row()}, chance=[False]
            )

    def test_errors_do_not_mutate_the_model(self):
        expected = self.table.search([0], budget=1)
        for patch in (
            {"budget": -1},
            {"budget": True},
            {"budget": 2**31 - 1},
            {"max_depth": 0},
            {"candidates": -1},
            {"fpu": float("nan")},
            {"c": -1},
            {"rule": "unknown"},
            {"transform": "other"},
            {"exclude": [[False]]},
            {"exclude": []},
            {"seed": -1},
            {"row_seeds": []},
            {"row_seeds": [2**64]},
            {"row_seeds": [False]},
            {"row_budgets": []},
            {"row_budgets": [True]},
            {"candidates": 0, "gumbel_scale": 0.1},
        ):
            with self.subTest(patch=patch), self.assertRaises((TypeError, ValueError)):
                self.table.search([0], **dict({"budget": 1}, **patch))
        with self.assertRaises(TypeError):
            self.table.search([True], budget=1)
        for states in ([], [0, 3], [-1]):
            with self.assertRaises(ValueError):
                self.table.search(states, budget=1)
        self.assertEqual(self.table.search([0], budget=1), expected)
