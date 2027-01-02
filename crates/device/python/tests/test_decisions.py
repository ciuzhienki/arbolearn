"""Direct V-trace from the policy and value at each recorded decision."""

import math
import os
import unittest
from importlib.util import find_spec

from arbolearn_native import AdvantageBatch, RootBatch, Table, TraceBatch, vtrace

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

CUDA = 0 if TEST_CUDA else None


class Decisions(unittest.TestCase):
    def test_boundary_ids_on_a_score_snapshot(self):
        scores = RootBatch([[2.0, 0.0], [8.0, 4.0]], cuda=CUDA)
        path = {
            "rewards": [[1.0, 2.0], [3.0, 4.0]],
            "discounts": [[0.0, 1.0], [1.0, 1.0]],
            "roots": [[0, 0], [0, 0]],
            "actions": [[0, 0], [1, 0]],
            "behavior": [[0.5, 0.5], [0.5, 0.5]],
            "bootstrap_roots": [[99, 99], [99, 1]],
        }
        self.assertEqual(scores.vtrace(**path).run(), [[1.0, 14.0], [2.0, 12.0]])
        with self.assertRaisesRegex(ValueError, "row 2"):
            scores.vtrace(**path, epsilon=1.0)
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            scores.vtrace(**path, bootstrap=path["rewards"])
        self.assertEqual(
            scores.advantages(**path, epsilon=1.0, gamma=0.0).run(),
            [[0.0, 1.0], [2.0, 3.0]],
        )

    def test_recording_follows_the_current_snapshot_at_cuts_and_the_last_step(self):
        table = Table.from_columns(
            player=[0, 1],
            value=[[0.0, 0.0]] * 2,
            legal=[[True, True]] * 2,
            priors=[[1.0, 1.0]] * 2,
            child=[[0, 0], [1, 1]],
            reward=[[[3.0, 2.0], [-1.0, 6.0]]] * 2,
            discount=[[0.0, 0.0]] * 2,
            cuda=CUDA,
        )
        trees = table.search(
            [0, 1], budget=8, candidates=2, max_depth=1, retain_tree=True
        )
        greedy = trees.decisions()
        uniform = trees.decisions(root={"epsilon": 1.0})
        del trees, table
        for n in (1, 129):
            data = {
                "rewards": [[[1.0, 2.0]], [[5.0, 6.0]]] * n,
                "discounts": [[0.5], [0.5]] * n,
                "cuts": [[True], [True]] * n,
                "roots": [[0], [1]] * n,
                "actions": [[0], [1]] * n,
                "behavior": [[0.5], [0.5]] * n,
                "bootstrap_roots": [[1], [0]] * n,
            }
            data["cuts"][-1] = [False]
            self._check_boundary_inputs(data, greedy, uniform, n)
            if find_spec("numpy"):
                import numpy as np

                arrays = {key: np.asarray(x) for key, x in data.items()}
                self._check_boundary_inputs(arrays, greedy, uniform, n)

    def _check_boundary_inputs(self, data, greedy, uniform, n):
        recording = greedy.record(**data)
        self.assertEqual(recording.device_bytes, 2 * n * 40 if CUDA is not None else 0)
        self.assertEqual(recording.returns(greedy), [[[0.5, 5.0]], [[6.5, 7.0]]] * n)
        expected = [[[1.5, 4.0]], [[5.5, 8.0]]] * n
        centered = [[[0.5, 0.0]], [[4.5, 4.0]]] * n
        self.assertEqual(uniform.returns(**data), expected)
        self.assertEqual(uniform.advantages(**data).run(), centered)
        self.assertEqual(recording.returns(uniform), expected)
        self.assertEqual(recording.returns(uniform, advantages=True), centered)
        self.assertEqual(recording.advantages(uniform).run(), centered)
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            greedy.record(**data, bootstrap=data["rewards"])
        with self.assertRaises(ValueError):
            greedy.record(**dict(data, bootstrap_roots=[[0]]))
        wrong = [[1], [0]] * n
        wrong[-1] = [2]
        invalid = greedy.record(**dict(data, bootstrap_roots=wrong))
        with self.assertRaisesRegex(ValueError, f"row {2 * n - 1}"):
            invalid.returns(uniform)

    def test_direct_reuse_and_independent_snapshot(self):
        roots = RootBatch(
            [[2.0, 4.0, float("nan")], [1.0, 3.0, 7.0]],
            counts=[[2, 1, 0], [2, 3, 1]],
            eligible=[[True, True, False], [True] * 3],
            cuda=CUDA,
        )
        rewards = [[1.0, 2.0], [8.0, 4.0], [1.0, -1.0]]
        discounts = [[1.0, 0.5], [0.0, 0.5], [1.0, 0.0]]
        ids = [[0, 1], [1, 0], [0, 1]]
        actions = [[0, 1], [1, 0], [1, 2]]
        mu = [[0.5, 0.25], [1.0, 0.5], [0.125, 0.4]]
        cuts = [[False, True], [False, False], [False, False]]
        boot = [[math.nan, 3.0], [math.nan, math.nan], [7.0, math.nan]]
        for rule in [
            {"use_visits": True},
            {"temperature": 1.0},
            {"elite": 2},
            {"epsilon": 0.2},
            {},
        ]:
            policy, values = roots.targets(**rule)
            batch = roots.vtrace(
                rewards,
                discounts,
                actions,
                mu,
                roots=ids,
                cuts=cuts,
                bootstrap=boot,
                **rule,
            )
            self.assertIsInstance(batch, TraceBatch)
            roots.values(epsilon=0.9)
            vals = [[values[i] for i in row] for row in ids]
            ps = [
                [policy[i][a] for i, a in zip(row, act, strict=True)]
                for row, act in zip(ids, actions, strict=True)
            ]
            nv = [[vals[1][0], 3.0], vals[2], [7.0, math.nan]]
            self.assertEqual(batch.shape, (3, 2))
            for gamma, decay in [(0.0, 1.0), (1.0, 1.0), (0.97, 0.44)]:
                expected = vtrace(
                    rewards,
                    discounts,
                    vals,
                    nv,
                    cuts=cuts,
                    target=ps,
                    behavior=mu,
                    gamma=gamma,
                    trace_decay=decay,
                )
                actual = batch.run(gamma=gamma, trace_decay=decay)
                for row, want in zip(actual, expected, strict=True):
                    for x, y in zip(row, want, strict=True):
                        self.assertAlmostEqual(x, y, places=12)

                prepared = roots.advantages(
                    rewards,
                    discounts,
                    actions,
                    mu,
                    roots=ids,
                    cuts=cuts,
                    bootstrap=boot,
                    gamma=gamma,
                    **rule,
                )
                self.assertIsInstance(prepared, AdvantageBatch)
                self.assertEqual(prepared.shape, (3, 2))
                roots.targets(temperature=2.0)
                for weight in (0.0, decay, 1.0):
                    reference = vtrace(
                        rewards,
                        discounts,
                        vals,
                        nv,
                        cuts=cuts,
                        target=ps,
                        behavior=mu,
                        gamma=gamma,
                        trace_decay=weight,
                        advantages=True,
                    )
                    actual = prepared.run(trace_decay=weight)
                    for row, want in zip(actual, reference, strict=True):
                        for x, y in zip(row, want, strict=True):
                            self.assertAlmostEqual(x, y, places=12)

    def test_center_before_scanning_and_ignore_only_closed_bootstraps(self):
        v = 1e16
        roots = RootBatch([[v]], cuda=CUDA)
        args = ([[1.0]] * 3, [[1.0]] * 3, [[0]] * 3, [[1.0]] * 3)
        options = {"roots": [[0]] * 3}
        with self.assertRaises(ValueError):
            roots.advantages(*args, **options)
        with self.assertRaises(TypeError):
            roots.advantages(*args, **options, gamma=None)
        with self.assertRaises(ValueError):
            roots.advantages(*args, **options, gamma=math.nan)
        batch = roots.advantages(*args, **options, gamma=0.0)
        self.assertEqual(batch.run(), [[-v]] * 3)
        prepared = roots.advantages(
            *args, **options, bootstrap=[[math.nan], [math.nan], [v]]
        )
        self.assertEqual(prepared.run(trace_decay=0.5), [[1.75], [1.5], [1.0]])
        with self.assertRaises(TypeError):
            prepared.run(gamma=1.0)

    def test_boundary_and_slot_errors(self):
        roots = RootBatch([[2.0, 4.0, 0.0]], eligible=[[True, True, False]], cuda=CUDA)

        def build(a=1, d=1.0, mu=0.5, **kwargs):
            return roots.vtrace([[8.0]], [[d]], [[a]], [[mu]], **kwargs)

        for options in (
            {},
            {"a": 2, "d": 0.0},
            {"a": 3},
            {"a": -1},
            {"mu": 0.0},
            {"roots": [[2]]},
            {"bootstrap": [[math.inf]]},
            {"cuts": [[True]], "bootstrap": [[]]},
        ):
            with self.assertRaises(ValueError):
                build(**options)
        for options in ({"cuts": [[0]]}, {"a": True}, {"roots": [[0.0]]}):
            with self.assertRaises(TypeError):
                build(**options)
        self.assertEqual(build(d=0.0).run(), [[8.0]])
        self.assertEqual(build(a=0).run(), [[4.0]])
        self.assertEqual(build(bootstrap=[[2.0]]).run(gamma=0.5), [[9.0]])

    def test_inputs_are_time_major(self):
        roots = RootBatch([[2.0, 4.0], [1.0, 3.0]], cuda=CUDA)
        batch = roots.vtrace(
            [[1.0], [8.0]], [[1.0], [0.0]], [[0], [1]], [[0.5], [1.0]], epsilon=1.0
        )
        self.assertEqual(batch.run(gamma=0.5), [[3.5], [5.0]])
        with self.assertRaises(ValueError):
            roots.vtrace([[1.0]], [[0.0]], [[0]], [[1.0]])
