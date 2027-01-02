"""Re-evaluating fixed support without consulting the model again."""

import gc
import math
import os
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

from arbolearn_native import (
    Affine,
    DecisionBatch,
    DecisionSteps,
    Forest,
    Prediction,
    Recurrent,
    RootBatch,
    RootRule,
    Table,
    Transition,
    VectorTargets,
)

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


def game():
    # Player 1 maximizes their own coordinate, so prefers [0, 4] to [6, -1].
    states = [
        Prediction(0, 0, [0.0, 0.0], [1.0, 1.0]),
        Prediction(1, 1, [28.0, -40.0], [1.0, 1.0]),
        Prediction(2, 0, [0.0, 0.0], [None, None]),
    ]
    children = [[1, 2], [2, 2], [2, 2]]
    rewards = [[[1.0, 0.0], [2.0, -1.0]], [[0.0, 4.0], [6.0, -1.0]], [[0.0, 0.0]] * 2]
    return states, children, rewards


def model(cuda):
    states, children, rewards = game()
    return Table(
        [
            dict(
                node._asdict(),
                legal=[node.state != 2] * 2,
                child=children[node.state],
                reward=rewards[node.state],
                discount=[0.5, 0.5],
            )
            for node in states
        ],
        cuda=cuda,
    )


PARAMS = {"budget": 64, "rule": "uct", "c": 6.0, "candidates": 0}


class FixedSupport(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None

    def test_cuda_targets_preserve_player_width(self):
        trees = model(self.cuda).search([1, 0, 1], **PARAMS, retain_tree=True)
        for run in (
            trees.decisions().cuda_targets,
            trees.cuda_targets,
            trees.cuda_improved_targets,
        ):
            if self.cuda is None:
                with self.assertRaises(BufferError):
                    run()
                continue
            policy, value = run()
            self.assertEqual(policy.shape, (3, 2))
            self.assertEqual(value.shape, (3, 2))

    def test_one_actor_with_two_payoff_coordinates(self):
        source = model(self.cuda)
        forest = source.search([1, 0], **PARAMS, retain_tree=True)
        greedy = forest.targets()
        self.assertIsInstance(greedy, VectorTargets)
        deterministic = RootRule(argmax=True)
        self.assertEqual(
            forest.targets(interior=deterministic, root=deterministic), greedy
        )
        self.assertEqual(greedy.policy, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(greedy.value, [[0.0, 4.0], [2.0, -1.0]])
        # Uniform play below root 0 changes its first move from [1,2] to [2.5,0.75].
        mixed = forest.targets(interior=RootRule(epsilon=1.0), root={"epsilon": 0.5})
        self.assertEqual(mixed.policy, [[0.75, 0.25]] * 2)
        self.assertEqual(mixed.value, [[1.5, 2.75], [2.375, 0.3125]])
        counts = forest.targets(interior={"elite": 2}, root={"use_visits": True})
        self.assertEqual(
            counts.policy, [[v / 64 for v in row] for row in forest.result().visits]
        )
        self.assertEqual(forest.targets(), greedy)
        masked = source.search(
            [1, 0],
            exclude=[[False, True], [True, False]],
            search_single_action=True,
            **PARAMS,
            retain_tree=True,
        )
        self.assertEqual(masked.targets(root={"temperature": 4.0}), greedy)

    def test_root_exclusions_and_an_illegal_slot_survive_a_change_of_actor(self):
        # The excluded [4,4] would win at root 0. The middle move is illegal at state 1.
        states = [
            Prediction(0, 0, [0.0, 0.0], [1.0, 1.0, 1.0]),
            Prediction(1, 1, [2.0, -2.0], [1.0, None, 1.0]),
            Prediction(2, 0, [0.0, 0.0], [None] * 3),
        ]
        children = [[1, 2, 2], [2] * 3, [2] * 3]
        rewards = [
            [[2.0, 0.0], [2.0, 1.0], [4.0, 4.0]],
            [[-2.0, 3.0], [0.0, 0.0], [4.0, -1.0]],
            [[0.0, 0.0]] * 3,
        ]
        source = Table(
            [
                dict(
                    node._asdict(),
                    legal=[x is not None for x in node.priors],
                    child=children[i],
                    reward=rewards[i],
                    discount=[0.5] * 3,
                )
                for i, node in enumerate(states)
            ],
            cuda=self.cuda,
        )
        f = source.search(
            [0, 1],
            **PARAMS,
            exclude=[[False, False, True], [False] * 3],
            retain_tree=True,
        )
        first = f.targets(root={"epsilon": 0.25})
        self.assertEqual(first.policy, [[0.125, 0.875, 0.0], [0.875, 0.0, 0.125]])
        self.assertEqual(first.value, [[1.875, 1.0625], [-1.25, 2.5]])
        # Increasing exploration below root 0 moves its first action from [1,1.5] to [2.125,0.75].
        second = f.targets(interior={"epsilon": 0.75})
        self.assertEqual(second.policy, [[1.0, 0.0, 0.0]] * 2)
        self.assertEqual(second.value, [[2.125, 0.75], [-2.0, 3.0]])

    def test_each_player_has_an_independent_snapshot(self):
        source = model(self.cuda)
        report = source.search([0, 0], **PARAMS)
        forest = source.search([0, 0], **PARAMS, retain_tree=True)
        del source
        self.assertIsInstance(forest, Forest)
        self.assertEqual(forest.shape, (2, 2))
        self.assertGreater(forest.tree_bytes, 0)
        self.assertEqual(forest.result(), report)
        old = forest.revalue()
        self.assertIsInstance(old, RootBatch)
        self.assertEqual(old.targets().policy, [[0.0, 1.0]] * 2)
        self.assertEqual(old.values(epsilon=1.0), [1.5] * 2)
        self.assertEqual(forest.revalue(player=1).values(), [2.0] * 2)
        self.assertEqual(forest.revalue(epsilon=1.0).values(), [2.5] * 2)
        self.assertEqual(forest.revalue(elite=2).values(), [2.5] * 2)
        self.assertEqual(forest.revalue(temperature=0.1).values(), [2.0] * 2)
        self.assertEqual(forest.result(), report)
        del forest
        self.assertEqual(old.values(), [2.0] * 2)
        for i, row in enumerate(old.targets(use_visits=True).policy):
            self.assertEqual(row, [v / 64 for v in report.visits[i]])
        data = ([[5.0], [1.0]], [[1.0], [0.0]], [[1], [1]], [[1.0], [1.0]])
        values = old.vtrace(*data)
        advantage = old.advantages(*data)
        del old
        self.assertEqual(values.run(), [[6.0], [1.0]])
        self.assertEqual(advantage.run(compensated=True), [[4.0], [-1.0]])

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_original_arrays_survive_mutable_scratch(self):
        import numpy as np

        source = model(self.cuda)
        forest = source.search([1, 0], **PARAMS, retain_tree=True)
        report = forest.result(arrays=True)
        expected = source.search([1, 0], **PARAMS, arrays=True)
        targets = forest.targets(arrays=True)
        if self.cuda is None:
            another = forest.result(arrays=True)
            for a, b in zip(report, another, strict=True):
                self.assertTrue(np.shares_memory(a, b))
            del another
        for array in (*expected, *report, *targets):
            self.assertTrue(memoryview(array).readonly)
            self.assertTrue(array.flags.aligned)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        forest.targets(interior={"use_visits": True}, root={"elite": 2}, arrays=True)
        forest.revalue(use_visits=True)
        forest.revalue(player=1, epsilon=0.125)
        del forest, source
        gc.collect()
        for column in targets:
            self.assertFalse(column.flags.writeable)
            self.assertEqual(column.dtype, np.float64)
        np.testing.assert_array_equal(targets.policy, [[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_array_equal(targets.value, [[0.0, 4.0], [2.0, -1.0]])
        for old, new in zip(expected, report, strict=True):
            self.assertFalse(new.flags.writeable)
            self.assertEqual(old.dtype, new.dtype)
            np.testing.assert_array_equal(old, new)

    def test_actor_likelihood_stays_fixed_when_the_turn_changes(self):
        forest = model(self.cuda).search([1, 0], **PARAMS, retain_tree=True)
        saved = forest.decisions()
        self.assertIsInstance(saved, DecisionBatch)
        self.assertEqual(saved.shape, (2, 2, 2))
        self.assertEqual(saved.targets(), forest.targets())
        mixed = forest.decisions(interior={"epsilon": 1.0}, root={"epsilon": 0.5})
        del forest
        self.assertEqual(mixed.targets().policy, [[0.75, 0.25]] * 2)
        self.assertEqual(saved.targets().policy, [[1.0, 0.0], [0.0, 1.0]])
        inputs = {
            "roots": [[1, 0], [0, 1]],
            "actions": [[1, 1], [0, 1]],
            "rewards": [[[1.0, 2.0], [11.0, 22.0]], [[2.0, 8.0], [-2.0, 1.0]]],
            "discounts": [[1.0, 1.0], [0.0, 0.5]],
            "behavior": [[0.25, 0.75], [1.0, 0.25]],
            "cuts": [[False, True], [False, False]],
            "bootstrap": [[[math.nan] * 2] * 2, [[math.nan] * 2, [12.0, -8.0]]],
        }
        states = saved.vtrace(**inputs)
        edges = saved.advantages(**inputs, gamma=0.5)
        self.assertEqual(states.shape, (2, 2, 2))
        self.assertEqual(edges.shape, states.shape)
        # Invalid input points to a decision, independent of how many payoffs it has.
        with self.assertRaisesRegex(ValueError, "row 3"):
            saved.vtrace(**dict(inputs, actions=[[1, 1], [0, 2]]))
        with self.assertRaisesRegex(ValueError, "row 3"):
            saved.advantages(**dict(inputs, bootstrap=None))
        self.assertEqual(
            saved.advantages(**dict(inputs, bootstrap=None), gamma=0.0).shape,
            states.shape,
        )
        with self.assertRaises(ValueError):
            saved.vtrace(**dict(inputs, rewards=[[[0.0]] * 2] * 2))
        with self.assertRaises(ValueError):
            saved.vtrace(**dict(inputs, rewards=[[0.0] * 2] * 2))
        with self.assertRaises(TypeError):
            saved.advantages(**inputs, gamma=None)
        for centered, expected in (
            (False, states.run(gamma=0.5, trace_decay=0.5)),
            (True, edges.run(trace_decay=0.5)),
        ):
            self.assertEqual(
                saved.returns(
                    **inputs, gamma=0.5, trace_decay=0.5, advantages=centered
                ),
                expected,
            )
            with self.assertRaisesRegex(ValueError, "row 3"):
                saved.returns(
                    **dict(inputs, actions=[[1, 1], [0, 2]]), advantages=centered
                )
            with self.assertRaises(ValueError):
                saved.returns(**inputs, trace_decay=1.1, advantages=centered)
        with self.assertRaises(TypeError):
            saved.returns(**inputs, advantages=1)
        with self.assertRaises(TypeError):
            saved.returns(**inputs, arrays=None)
        del saved
        for compensated in (False, True):
            self.assertEqual(
                states.run(gamma=0.5, trace_decay=0.5, compensated=compensated),
                [[[1.5, 5.0], [0.0, 4.0]], [[2.0, 8.0], [1.0, -1.0]]],
            )
            self.assertEqual(
                edges.run(trace_decay=0.5, compensated=compensated),
                [[[-0.5, 6.0], [0.0, 0.0]], [[2.0, 4.0], [-1.0, 0.0]]],
            )

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_decision_buffers_outlive_the_batch_and_repeated_scans(self):
        import numpy as np

        forest = model(self.cuda).search([1, 0], **PARAMS, retain_tree=True)
        labels = forest.decisions()
        original = labels.targets(arrays=True)
        again = labels.targets(arrays=True)
        data = np.arange(4, dtype=np.float32).reshape(2, 1, 2)[:, :, ::-1]
        args = (data, np.zeros((2, 1)), np.array([[0], [1]]), np.ones((2, 1)))
        states = labels.vtrace(*args)
        advantages = labels.advantages(*args)
        expected = data.copy()
        data.fill(-17.0)
        del labels, forest
        with ThreadPoolExecutor(max_workers=3) as pool:
            reads = list(
                pool.map(lambda t: t.run(arrays=True), [states, advantages, states])
            )
        for column in (*original, *reads):
            self.assertFalse(column.flags.writeable)
        if self.cuda is None:
            self.assertTrue(np.shares_memory(original.policy, again.policy))
            self.assertTrue(np.shares_memory(original.value, again.value))
        np.testing.assert_array_equal(reads[0], expected)
        np.testing.assert_array_equal(reads[1], expected - original.value[:, None, :])
        np.testing.assert_array_equal(reads[2], expected)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_recording_owns_converted_and_contiguous_columns(self):
        import numpy as np

        forest = model(self.cuda).search([1, 0], **PARAMS, retain_tree=True)
        labels = forest.decisions()
        rewards = np.ndarray((2, 1, 2), dtype="d", buffer=bytearray(33), offset=1)
        rewards[:] = [[[1.0, 2.0]], [[5.0, 7.0]]]
        actions = np.ndarray((2, 1), dtype="I", buffer=bytearray(9), offset=1)
        actions[:, 0] = [0, 1]
        data = {
            "rewards": rewards,
            "discounts": np.array([[1.0], [0.0]], dtype=">f8"),
            "actions": actions,
            "roots": np.array([[1], [0]], dtype=np.int64)[::-1],
            "behavior": np.ones((2, 1)),
            "cuts": np.array([[2], [0]], dtype=np.uint8).view(np.bool_),
            "bootstrap": np.array([[[2.0, 3.0]], [[math.nan, math.nan]]]),
        }
        expected = [[[3.0, 5.0]], [[5.0, 7.0]]]
        self.assertEqual(labels.returns(**data), expected)
        with self.assertRaises(ValueError):
            labels.record(**dict(data, actions=np.array([[-1], [1]])))
        with self.assertRaises(ValueError):
            labels.record(**dict(data, cuts=data["cuts"].ravel()))
        with self.assertRaises(TypeError):
            labels.record(**dict(data, cuts=data["cuts"].view(np.uint8)))
        recording = labels.record(**data)
        for column in data.values():
            column.fill(0)
        self.assertEqual(recording.returns(labels), expected)
        self.assertEqual(recording.vtrace(labels).run(), expected)

    def test_one_recording_supports_multiple_policy_snapshots(self):
        forest = model(self.cuda).search([1, 0], **PARAMS, retain_tree=True)
        original = forest.decisions()
        alternate = forest.decisions(root={"epsilon": 1.0})
        small = model(self.cuda).search([1], **PARAMS, retain_tree=True).decisions()
        data = {
            "rewards": [[[1.0, 2.0]], [[4.0, 1.0]]],
            "discounts": [[0.5], [0.0]],
            "actions": [[0], [1]],
            "behavior": [[0.25], [0.75]],
        }
        trajectory = original.record(**data)
        self.assertIsInstance(trajectory, DecisionSteps)
        self.assertEqual(trajectory.shape, (2, 1, 2))
        self.assertEqual(trajectory.decision_shape, original.shape)
        expected = [
            alternate.returns(**data, gamma=0.9, trace_decay=0.7, advantages=a)
            for a in (False, True)
        ]
        self.assertNotEqual(
            original.returns(**data, gamma=0.9, trace_decay=0.7), expected[0]
        )
        with self.assertRaises(ValueError):
            small.record(**data)
        with self.assertRaises(ValueError):
            trajectory.returns(small)
        with self.assertRaises(TypeError):
            trajectory.returns(original, advantages=True, gamma=None)
        with self.assertRaises(TypeError):
            trajectory.vtrace(forest)
        invalid = original.record(**dict(data, behavior=[[1.0], [0.0]]))
        with self.assertRaisesRegex(ValueError, "row 1"):
            invalid.advantages(original)
        if self.cuda is not None:
            host = model(None).search([1, 0], **PARAMS, retain_tree=True).decisions()
            with self.assertRaisesRegex(ValueError, "backend"):
                trajectory.returns(host)
        data["rewards"][0][0][1] = -1e6
        del forest, original
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [
                pool.submit(
                    trajectory.returns,
                    alternate,
                    gamma=0.9,
                    trace_decay=0.7,
                    advantages=flag,
                )
                for flag in (False, True)
            ]
            outputs = [job.result() for job in runs]
        self.assertEqual(outputs, expected)
        states = trajectory.vtrace(alternate)
        edges = trajectory.advantages(alternate, gamma=0.9)
        del trajectory, alternate
        self.assertEqual(states.run(gamma=0.9, trace_decay=0.7), expected[0])
        self.assertEqual(edges.run(trace_decay=0.7), expected[1])

    def test_partial_decisions_and_failures_are_local(self):
        source = model(self.cuda)
        for options in ({"arrays": True}, {"targets_for": 0}):
            with self.assertRaises(ValueError):
                source.search([0], retain_tree=True, **PARAMS, **options)
        with self.assertRaises(TypeError):
            source.search([0], retain_tree=1, **PARAMS)
        empty = source.search([0, 2], retain_tree=True, **PARAMS)
        self.assertEqual(empty.result().action[1], -1)
        with self.assertRaises(ValueError):
            empty.revalue()
        with self.assertRaises(ValueError):
            empty.targets()
        partial = source.search([0], budget=1, retain_tree=True)
        self.assertEqual(partial.revalue(elite=100).values(), [15.0])
        self.assertEqual(
            partial.targets(interior={"elite": 100}).value, [[15.0, -20.0]]
        )
        with self.assertRaises(ValueError):
            partial.targets(root={"elite": 2})
        for options in [
            {"root": False},
            {"arrays": 1},
            {"interior": {"unknown": 1}},
            {"root": {"use_visits": 1}},
        ]:
            with self.assertRaises(TypeError):
                partial.targets(**options)
        for options in [
            {"root": {"epsilon": 1.5}},
            {"interior": {"epsilon": 0.0, "elite": 1}},
        ]:
            with self.assertRaises(ValueError):
                partial.targets(**options)
        self.assertEqual(partial.revalue().targets(epsilon=1.0).policy, [[1.0, 0.0]])
        forest = source.search([0], **PARAMS, retain_tree=True)
        for invalid in [
            {"epsilon": 0.5, "use_visits": True},
            {"temperature": math.nan},
            {"elite": 3},
            {"elite": 0},
            {"player": 2},
            {"player": -1},
        ]:
            with self.assertRaises(ValueError):
                forest.revalue(**invalid)
        for invalid in [{"elite": True}, {"player": False}, {"use_visits": 1}]:
            with self.assertRaises(TypeError):
                forest.revalue(**invalid)
        self.assertEqual(forest.revalue().values(), [2.0])

    def test_recurrent_callbacks_and_handles_are_released(self):
        class Notify:
            def __init__(self):
                self.count = 0

            def __call__(self, queries):
                self.count += len(queries)
                return [
                    Transition(
                        states[children[q.state][q.action]],
                        rewards[q.state][q.action],
                        0.5,
                    )
                    for q in queries
                ]

        states, children, rewards = game()
        for cached in [False, True]:
            callback = Notify()
            ref = weakref.ref(callback)
            src = Recurrent(
                states[:1], callback, workers=3, key=int if cached else None
            )
            forest = src.search([0] * 71, retain_tree=True, **PARAMS)
            self.assertEqual(callback.count, 4 if cached else 4 * 71)
            del src, callback
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(forest.targets().value, [[2.0, -1.0]] * 71)

            def read(player, forest=forest):
                return forest.revalue(player=player).values(epsilon=1.0)[-1]

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(read, [0, 1] * 6)), [1.5, 0.5] * 6)

    def test_affine_deep_tree_matches_exact_leaf_bootstrap(self):
        # Each continuation is worth 1 + .5 times its successor. The boundary head is 10.
        source = Affine(
            [[1.0]],
            [[[1.0, 1.0], [0.0, 0.0]]],
            [0.5],
            [[0.0, 10.0], [0.0, 0.0]],
            cuda=self.cuda,
        )
        forest = source.search(
            [0], budget=32, max_depth=4, search_single_action=True, retain_tree=True
        )
        self.assertEqual(forest.revalue().values(), [2.5])
        self.assertEqual(forest.targets().value, [[2.5]])
        self.assertNotEqual(forest.result().qvalues[0][0], [2.5])
