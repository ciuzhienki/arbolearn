"""The same fixed policy serves independent recordings and survives its source."""

import math
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from arbolearn_native import ActionSteps, PreparedRoots, RootBatch

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

CUDA = 0 if TEST_CUDA else None


def roots():
    return RootBatch(
        [[2, 6, math.nan]],
        counts=[[1, 1, 0]],
        eligible=[[True, True, False]],
        cuda=CUDA,
    )


def record(policy, slot):
    return policy.traces([[1], [4]], [[1], [0]], [[slot]], successors=[[0], [17]]).run()


class Prepared(unittest.TestCase):
    def test_policies_share_evidence_and_survive_later_calls(self):
        batch = roots()
        rules = [{}, {"use_visits": True}, {"temperature": 2.5}, {}, {"elite": 2}]
        expected = [record(batch.prepare(**opts), 0) for opts in rules]
        results = batch.prepare_many(iter(rules), workers=1 if CUDA is not None else 2)
        for bad in [[], [{}, {"epsilon": -1.0}], [{"argmax": True}, {"elite": 3}]]:
            with self.assertRaises(ValueError):
                batch.prepare_many(bad)
        with self.assertRaises(TypeError):
            batch.prepare_many([{"workers": 1}])
        batch.prepare_many([{"argmax": True}, {"epsilon": 0.5}])
        del batch
        with ThreadPoolExecutor(max_workers=2) as pool:
            observed = list(pool.map(lambda policy: record(policy, 0), results))
        self.assertEqual(observed, expected)
        self.assertNotEqual(observed[0], observed[1])

    def test_lifetime_and_zero_mass(self):
        batch = roots()
        greedy = batch.prepare()
        uniform = batch.prepare(use_visits=True, workers=1 if CUDA is not None else 2)
        self.assertIsInstance(greedy, PreparedRoots)
        self.assertEqual(greedy.shape, (1, 3))
        self.assertEqual(batch.values(epsilon=0.5), [5])
        del batch
        with self.assertRaises(ValueError):
            record(greedy, 2)
        self.assertEqual(record(greedy, 0), [[7], [4]])
        self.assertEqual(record(uniform, 0), [[6], [4]])
        self.assertEqual(record(uniform, 1), [[4], [4]])
        with ThreadPoolExecutor(max_workers=2) as pool:
            values = list(pool.map(lambda slot: record(uniform, slot), [1, 0] * 3))
        self.assertEqual(values, [[[4], [4]], [[6], [4]]] * 3)

    def test_centered_and_uncentered_decisions_include_final_roots(self):
        batch = roots()
        source = ([[1], [4]], [[1], [1]], [[1], [0]], [[0.5], [1]])
        steps = {"roots": [[0], [0]], "bootstrap_roots": [[17], [0]]}
        for rule in [{}, {"epsilon": 0.25}, {"temperature": 3.5}, {"elite": 1}]:
            labels = batch.prepare(**rule)
            for method, kw in [("vtrace", {}), ("advantages", {"gamma": 0.5})]:
                expected = getattr(batch, method)(*source, **steps, **rule, **kw)
                observed = getattr(labels, method)(*source, **steps, **kw)
                self.assertEqual(observed.run(), expected.run())
        with self.assertRaises(TypeError):
            labels.advantages(*source, **steps, gamma=None)
        with self.assertRaises(ValueError):
            labels.vtrace([[1]], [[0]], [[2]], [[1]])
        with self.assertRaises(ValueError):
            labels.advantages(*source, **steps, gamma=-1)

    def test_one_recording_is_independent_of_the_attached_policy(self):
        batch = roots()
        greedy, uniform = batch.prepare(), batch.prepare(use_visits=True)
        self.assertEqual(greedy.targets(), batch.targets())
        self.assertEqual(uniform.targets(), batch.targets(use_visits=True))
        rewards = [[1.0], [4.0]]
        args = (rewards, [[1], [0]], [[1], [0]], [[1], [1]])
        ids = [[0], [0]]
        recorded = uniform.record(*args, roots=ids)
        self.assertEqual(recorded.shape, (2, 1))
        self.assertEqual(recorded.decision_shape, (1, 3))
        for policy in [greedy, uniform]:
            for centered in [False, True]:
                once = policy.returns(*args, roots=ids, gamma=0.5, advantages=centered)
                self.assertEqual(
                    once, recorded.returns(policy, gamma=0.5, advantages=centered)
                )
        rewards[0][0] = 10.0
        self.assertEqual(recorded.returns(greedy), [[7], [6]])
        self.assertEqual(recorded.advantages(greedy, gamma=0.5).run(), [[-2], [0]])
        self.assertEqual(recorded.vtrace(uniform).run(), [[4.5], [4]])
        with self.assertRaises(ValueError):
            recorded.returns(RootBatch([[1.0]], cuda=CUDA).prepare())
        with self.assertRaises(ValueError):
            greedy.returns([[1]], [[0]], [[2]], [[1]])

    def test_action_returns_validate_cuts_and_keep_zero_mass(self):
        policy = roots().prepare()
        ids = [[0], [999]]
        for slot in [-1, 0, 1]:
            for mu in (None, [[0.5]]):
                args = ([[1.0], [4.0]], [[1.0], [0.0]], [[slot]])
                expected = policy.traces(*args, successors=ids, behavior=mu).run(
                    gamma=0.75
                )
                self.assertEqual(
                    policy.action_returns(
                        *args, successors=ids, behavior=mu, gamma=0.75
                    ),
                    expected,
                )
        with self.assertRaises(ValueError):
            policy.action_returns([[1], [4]], [[1], [0]], [[2]], successors=ids)
        self.assertEqual(policy.action_returns([[3]], [[1]], []), [[9]])

    def test_current_root_scan_matches_prepared_decisions(self):
        current = roots()
        ids = [[0], [0], [0]]
        rewards = [[1.0], [2.0], [3.0]]
        discounts = [[1.0], [1.0], [0.0]]
        actions = [[1], [0], [1]]
        for rule in [{}, {"use_visits": True}, {"epsilon": 0.5}, {"temperature": 0.5}]:
            labels = current.prepare(**rule)
            for centered in [True, False]:
                options = {
                    "roots": ids,
                    "cuts": [[True], [False], [False]],
                    "bootstrap_roots": ids,
                    "advantages": centered,
                    "gamma": 0.75,
                    "trace_decay": 0.5,
                }
                args = (rewards, discounts, actions, [[1.0], [0.5], [0.5]])
                result = current.returns(*args, **options, **rule)
                expected = labels.returns(*args, **options)
                for row, reference in zip(result, expected, strict=True):
                    self.assertAlmostEqual(row[0], reference[0])
            for behavior in [None, [[0.25], [1.0]]]:
                options = {
                    "successors": ids,
                    "behavior": behavior,
                    "gamma": 0.75,
                    "trace_decay": 0.5,
                }
                args = (rewards, discounts, actions[:-1])
                result = current.action_returns(*args, **options, **rule)
                expected = labels.action_returns(*args, **options)
                for row, reference in zip(result, expected, strict=True):
                    self.assertAlmostEqual(row[0], reference[0])
        self.assertEqual(current.action_returns([[3]], [[1]], []), [[9.0]])
        with self.assertRaises(ValueError):
            current.returns([[3]], [[0]], [[2]], [[1.0]])
        with self.assertRaises(ValueError):
            current.action_returns([[3]], [[0]], [], gamma=2.0)
        with self.assertRaises(TypeError):
            current.returns([[3]], [[0]], [[1]], [[1.0]], advantages=1)

    def test_fixed_rule_options_follow_root_validation(self):
        batch = roots()
        for invalid in [{"temperature": 0}, {"elite": 3}, {"workers": 0}]:
            with self.assertRaises(ValueError):
                batch.prepare(**invalid)
        with self.assertRaises(ValueError):
            RootBatch([[1.0]]).prepare(use_visits=True)
        with self.assertRaises(TypeError):
            batch.prepare().traces([[0]], [[0]], [], epsilon=0.5)

    def test_saved_successor_slots_are_independent_of_policy_and_critic(self):
        uniform = roots().prepare(use_visits=True)
        greedy = roots().prepare()
        other = greedy.with_critic(
            RootBatch([[5, 1, math.nan]], eligible=[[True, True, False]], cuda=CUDA)
        )
        for behavior in [None, [[0.75]]]:
            r, d, a, ids = [[1.0], [4.0]], [[1.0], [0.0]], [[0]], [[0], [999]]
            saved = greedy.record_actions(r, d, a, successors=ids, behavior=behavior)
            self.assertIsInstance(saved, ActionSteps)
            self.assertEqual(saved.shape, (2, 1))
            self.assertEqual(saved.decision_shape, (1, 3))
            self.assertEqual(saved.device_bytes, 80 if CUDA is not None else 0)
            policies = [uniform, greedy, other, uniform]
            expected = [
                p.action_returns(r, d, a, successors=ids, behavior=behavior)
                for p in policies
            ]
            frozen = saved.traces(greedy)
            r[0][0] = 99
            a[0][0] = 2
            ids[0][0] = 127
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(saved.returns, policies)), expected)
            self.assertEqual(frozen.run(), expected[1])
            self.assertEqual(saved.traces(other).run(), expected[2])
            with self.assertRaises(ValueError):
                saved.returns(RootBatch([[0]], cuda=CUDA).prepare())
            with self.assertRaises(ValueError):
                saved.returns(greedy, trace_decay=1.5)
        with self.assertRaises(ValueError):
            greedy.record_actions([[0], [0]], [[1], [0]], [[0]])
        terminal = greedy.record_actions([[2]], [[0]], [])
        self.assertEqual(terminal.returns(greedy), [[2]])
