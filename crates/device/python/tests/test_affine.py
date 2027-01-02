"""Compare model-based planning with a hand-built cycle and one-step decisions."""

import math
import os
import unittest
from importlib.util import find_spec

from arbolearn_native import Affine, Table

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

WAIT = [[1.0, 0.0], [1.0, 0.0]]
SELL = [[0.0, 1.0], [0.0, 0.0]]
HEAD = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]


class AffineModel(unittest.TestCase):
    def test_schedule_rejects_unavailable_and_unknown_names(self):
        for name in ("warp", "thread", "unknown"):
            with self.assertRaisesRegex(ValueError, "schedule"):
                Affine([[1.0]], [WAIT], [0.75], schedule=name)
        if self.cuda is not None:
            for name in ("inline", "batch", "typo"):
                with self.assertRaisesRegex(ValueError, "schedule"):
                    Affine([[1.0]], [WAIT], [0.75], schedule=name, cuda=self.cuda)

    def test_inline_and_batched_cpu_predictions(self):
        for precision in ("f64", "f32", "f32-compensated"):

            def result(schedule, precision=precision):
                model = Affine(
                    [[1.0], [8.0]],
                    [WAIT, SELL],
                    [0.75, 0.0],
                    HEAD,
                    workers=2,
                    tree_precision=precision,
                    schedule=schedule,
                )
                return model.search([0, 1] * 35, budget=17, max_depth=4)

            expected = result(None)
            self.assertEqual(expected, result("inline"))
            self.assertEqual(expected, result("batch"))

    def test_affine_warp_preserves_each_tree_precision(self):
        if self.cuda is None:
            self.skipTest("needs CUDA")
        states = [0, 1] * 18
        for precision in ("f64", "f32", "f32-compensated"):

            def result(schedule, precision=precision):
                model = Affine(
                    [[1.0], [8.0]],
                    [WAIT, SELL],
                    [0.75, 0.0],
                    HEAD,
                    cuda=self.cuda,
                    tree_precision=precision,
                    schedule=schedule,
                )
                return model.search(states, budget=17, max_depth=4, cuda_batch_limit=7)

            expected = result(None)
            self.assertEqual(expected, result("thread"))
            self.assertEqual(expected, result("warp"))

    def test_cuda_batch_limit_also_covers_recurrent_models(self):
        if self.cuda is None:
            self.skipTest("needs CUDA")
        model = Affine([[1.0], [8.0]], [WAIT, SELL], [0.75, 0.0], HEAD, cuda=self.cuda)
        states = [0, 1] * 21
        opts = {"budget": 17, "gumbel_scale": 1.0, "seed": 8}
        full = model.search(states, **opts)
        self.assertEqual(model.search(states, cuda_batch_limit=8, **opts), full)
        actions = model.search(states, cuda_batch_limit=8, actions_only=True, **opts)
        self.assertEqual(actions, full.action)
        expected = model.search(states, targets_for=0, **opts)
        blocked = model.search(states, targets_for=0, cuda_batch_limit=8, **opts)
        self.assertEqual(
            blocked.targets(use_visits=True), expected.targets(use_visits=True)
        )
        self.assertEqual(
            blocked.values(temperature=0.3), expected.values(temperature=0.3)
        )

    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None

    def test_two_state_cycle_matches_table(self):
        # First action flips x. The second action sets it to 1.
        transitions = [
            [[-1.0, 0.75], [1.0, -0.25]],
            [[0.0, -0.5], [1.0, 0.375]],
        ]
        head = [[0.0, 0.0, -0.75], [0.0, 0.0, 0.5]]
        model = Affine([[0.0], [1.0]], transitions, [0.5, 0.75], head, cuda=self.cuda)
        table = Table(
            [
                {
                    "player": 0,
                    "value": [value],
                    "legal": [True, True],
                    "priors": [0.5, 0.5],
                    "discount": [0.5, 0.75],
                    "child": child,
                    "reward": reward,
                }
                for value, child, reward in [
                    (0.5, [1, 1], [[-0.25], [0.375]]),
                    (-0.25, [0, 1], [[0.5], [-0.125]]),
                ]
            ],
            cuda=self.cuda,
        )
        budgets = [0, 1, 2, 7, 33, 64]
        results = []
        for decay in (0.5, 1.0):
            options = {
                "states": [0, 1, 1, 0, 0, 1],
                "budget": 64,
                "row_budgets": budgets,
                "row_seeds": range(6),
                "trace_decay": decay,
            }
            expected = table.search(**options)
            self.assertEqual(list(map(sum, expected.visits)), budgets)
            actual = model.search(**options)
            self.assertEqual(actual, expected)
            for precision in ("f32", "f32-compensated"):
                single = Affine(
                    [[0.0], [1.0]],
                    transitions,
                    [0.5, 0.75],
                    head,
                    cuda=self.cuda,
                    tree_precision=precision,
                )
                oracle = table.to_f32(compensated=precision == "f32-compensated")
                self.assertEqual(single.search(**options), oracle.search(**options))
            results.append(actual)
        self.assertNotEqual(*results)

    def test_predictions_and_snapshot(self):
        model = Affine([[1.0], [8.0]], [WAIT, SELL], [0.75, 0.0], HEAD, cuda=self.cuda)
        options = {"states": [0, 1], "budget": 2, "max_depth": 1}
        result = model.search(**options)
        self.assertEqual(result.qvalues, [[[1.5], [1.0]], [[6.75], [8.0]]])
        self.assertEqual(result.action, [0, 1])
        batch = model.search(**options, targets_for=0)
        self.assertEqual(batch.shape, (2, 2))
        self.assertEqual(batch.values(), [1.5, 8.0])
        plain = Affine([[1.0]], [WAIT, SELL], [0.75, 0.0], cuda=self.cuda)
        self.assertEqual(plain.search([0], budget=2).qvalues, [[[0.0], [1.0]]])

    def test_nonuniform_prior_and_masks(self):
        head = [[4.0, -4.0, 0.0], [1000.0, 1000.0, -1.0]]
        model = Affine([[1.0], [-1.0]], [WAIT, SELL], [0.75, 0.0], head, cuda=self.cuda)
        first = model.search([0, 1], budget=1)
        self.assertEqual(first.visits, [[1, 0], [0, 1]])
        excluded = model.search(
            [0, 1], budget=1, exclude=[[True, False], [False, True]]
        )
        self.assertEqual(excluded.action, [1, 0])

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_numpy_input_and_packed_results(self):
        import numpy as np

        data = map(np.asarray, ([[1.0], [8.0]], [WAIT, SELL], [0.75, 0.0], HEAD))
        model = Affine(*data, cuda=self.cuda)
        result = model.search(np.arange(2), budget=2, arrays=True)
        np.testing.assert_array_equal(result.action, [0, 1])
        np.testing.assert_array_equal(result.qvalues[..., 0], [[1.5, 1.0], [6.75, 8.0]])

    def test_tree_precision_validation(self):
        args = ([[1e39]], [WAIT, SELL], [1.0, 0.0], HEAD)
        Affine(*args, cuda=self.cuda)
        with self.assertRaisesRegex(ValueError, "tree_precision"):
            Affine(*args, cuda=self.cuda, tree_precision="mixed")
        for precision in ("f32", "f32-compensated"):
            with self.assertRaises(ValueError):
                Affine(*args, cuda=self.cuda, tree_precision=precision)

    def test_shapes_and_bad_data(self):
        for states, transitions, discounts, head in (
            ([], [WAIT], [1.0], None),
            ([[1.0], [1.0, 1.0]], [WAIT], [1.0], None),
            ([[1.0]], [], [], None),
            ([[1.0]], [WAIT, SELL], [1.0], None),
            ([[1.0]], [[[1.0], [0.0, 0.0, 0.0]]], [1.0], None),
            ([[1.0]], [WAIT], [1.0], [[1.0, 0.0, 1.0], [0.0]]),
            ([[1.0]], [WAIT], [1.01], None),
            ([[math.inf]], [WAIT], [1.0], None),
            ([[1.0]], [WAIT], [math.nan], None),
        ):
            with (
                self.subTest(data=(states, transitions, discounts, head)),
                self.assertRaises(ValueError),
            ):
                Affine(states, transitions, discounts, head)
