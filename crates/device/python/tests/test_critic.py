"""One table chooses the policy and a second table supplies the action values."""

import math
import os
import unittest

from arbolearn_native import RootBatch, Table, root_targets, root_values

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

BACKENDS = (None, 0) if TEST_CUDA else (None,)

# Visits give policies [1/2, 1/2] and [1/4, 3/4]. The critic values are 15 and 5.
# Under the scores alone they would be 4 and 1.5.
SCORES = [[2.0, 6.0], [3.0, 1.0]]
CRITIC = [[10.0, 20.0], [-4.0, 8.0]]
COUNTS = [[1, 1], [1, 3]]

# Lane one truncates, then ends an episode, then stops at a live last step.
PATH = {
    "rewards": [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]],
    "discounts": [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
    "next_actions": [[1, -1], [0, -1]],
    "successors": [[0, 1], [1, 99], [99, 0]],
}

# Current decisions, one root per step. The importance ratios are 1 and 1/2.
STEPS = {
    "rewards": [[1.0], [2.0]],
    "discounts": [[1.0], [1.0]],
    "actions": [[1], [0]],
    "behavior": [[0.5], [0.5]],
}


class Critic(unittest.TestCase):
    def test_fixed_policies_can_reuse_only_the_checked_critic(self):
        counts = [[1, 3, 0, 7], [0, 1, 2, 1]]
        mask = [[True, True, True, False], [True] * 4]
        scores = [[1, 4, 9, math.nan], [5, 2, 2, 3]]
        critic = [[6, 2, -8, math.inf], [3, -2, 8, 1]]
        pair = RootBatch(scores, critic=critic, counts=counts, eligible=mask)
        single = RootBatch(critic, counts=counts, eligible=mask)
        scores[0][0] = math.inf
        critic[1][0] = math.nan
        for options in ({"use_visits": True}, {"epsilon": 1.0}):
            expected = single.targets(**options)
            self.assertEqual(pair.values(**options), expected.value)
            self.assertEqual(pair.targets(workers=2, **options), expected)
            self.assertEqual(pair.prepare(**options).targets(), expected)
        self.assertEqual(pair.values(argmax=True), [-8, 3])
        for a, b in ((scores, [[1.0] * 4] * 2), ([[1.0] * 4] * 2, critic)):
            with self.assertRaises(ValueError):
                RootBatch(a, critic=b, counts=counts, eligible=mask)
            with self.assertRaises(ValueError):
                root_values(a, critic=b, visits=counts, eligible=mask)

    def assert_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for x, y in zip(actual, expected, strict=True):
            if isinstance(y, list):
                self.assert_close(x, y)
            else:
                self.assertAlmostEqual(x, y, places=12)

    def test_scores_choose_the_policy_and_the_critic_sets_its_value(self):
        q = [[1.0, 5.0, 3.0, 3.0], [2.0, 2.0, 2.0, 2.0]]
        critic = [[8.0, 4.0, 2.0, -2.0], [1.0, 3.0, 5.0, 7.0]]
        counts = [[1, 1, 2, 4], [1, 1, 1, 1]]
        uniform = [0.25] * 4
        cases = [
            ({}, [[0, 1, 0, 0], uniform], [4, 4]),
            ({"argmax": True}, [[0, 1, 0, 0], [1, 0, 0, 0]], [4, 1]),
            ({"elite": 2}, [[0, 0.5, 0.25, 0.25], uniform], [2, 4]),
            ({"epsilon": 0.5}, [[0.125, 0.625, 0.125, 0.125], uniform], [3.5, 4]),
            ({"use_visits": True}, [[0.125, 0.125, 0.25, 0.5], uniform], [1, 4]),
        ]
        for cuda in BACKENDS:
            batch = RootBatch(q, critic=critic, counts=counts, cuda=cuda)
            for rule, policy, value in cases:
                with self.subTest(rule=rule):
                    result = batch.targets(**rule)
                    self.assert_close(result.policy, policy)
                    self.assert_close(result.value, value)
                    self.assert_close(batch.values(**rule), value)
                    options = dict(rule)
                    if options.pop("use_visits", False):
                        options["visits"] = counts
                    single = root_targets(q, critic=critic, cuda=cuda, **options)
                    self.assert_close(single.policy, policy)
                    self.assert_close(single.value, value)

            # A critic far from the scores must leave the softmax weights alone.
            soft = batch.targets(temperature=0.5)
            weights = [math.exp((x - 5.0) / 0.5) for x in q[0]]
            policy = [x / sum(weights) for x in weights]
            self.assert_close(soft.policy, [policy, uniform])
            value = sum(p * x for p, x in zip(policy, critic[0], strict=True))
            self.assert_close(soft.value, [value, 4])

    def test_omitting_the_critic_uses_the_scores(self):
        for cuda in BACKENDS:
            for options in ({}, {"critic": None}, {"critic": SCORES}):
                batch = RootBatch(SCORES, counts=COUNTS, cuda=cuda, **options)
                self.assert_close(batch.values(), [6, 3])
                self.assert_close(batch.values(use_visits=True), [4, 1.5])
                self.assert_close(
                    root_targets(SCORES, cuda=cuda, **options).value, [6, 3]
                )

    def test_masks_apply_to_both_tables(self):
        q = [[math.nan, 2.0, 5.0], [7.0, 1.0, math.inf]]
        critic = [[math.inf, 10.0, 20.0], [-3.0, 5.0, math.nan]]
        mask = [[False, True, True], [True, True, False]]
        counts = [[9, 3, 1], [1, 3, 9]]
        for cuda in BACKENDS:
            batch = RootBatch(q, critic=critic, eligible=mask, counts=counts, cuda=cuda)
            self.assert_close(batch.values(), [20, -3])
            self.assert_close(batch.values(epsilon=1.0), [15, 1])
            result = batch.targets(use_visits=True)
            self.assert_close(result.policy, [[0, 0.75, 0.25], [0.25, 0.75, 0]])
            self.assert_close(result.value, [12.5, 3])
            # A recorded action must be legal, whatever the critic holds there.
            with self.assertRaises(ValueError):
                batch.traces(
                    [[0.0], [1.0]], [[1.0], [0.0]], [[0]], successors=[[0]] * 2
                )
            with self.assertRaises(ValueError):
                batch.vtrace([[1.0]], [[0.0]], [[2]], [[1.0]], roots=[[1]])

    def test_first_maximum_and_ties_cross_a_block_of_32_slots(self):
        scores = [4.0 if i in (0, 31, 32, 65) else -2.0 for i in range(67)]
        # The critic peaks at slot 66, which the scores never select.
        critic = [float(i) for i in range(67)]
        mask = [[i >= lower for i in range(67)] for lower in (0, 1, 32, 33)]
        winners = [0, 31, 32, 65]
        for cuda in BACKENDS:
            batch = RootBatch(
                [scores] * 4, critic=[critic] * 4, eligible=mask, cuda=cuda
            )
            first = batch.targets(argmax=True)
            self.assertEqual(
                first.policy, [[float(i == j) for i in range(67)] for j in winners]
            )
            self.assert_close(first.value, winners)
            self.assert_close(batch.values(argmax=True), winners)
            self.assert_close(batch.values(), [32, 128 / 3, 48.5, 65])
            self.assert_close(batch.prepare(argmax=True).targets().value, winners)

    def test_action_traces_subtract_the_critic_at_the_recorded_action(self):
        tree = [
            ((1.0, 1.0), [[10.375, 9], [8.75, 5], [3, 21]]),
            ((0.5, 1.0), [[4.84375, 6.5], [5.375, 5], [3, 13.5]]),
            ((1.0, 0.0), [[16, 9], [7, 5], [3, 21]]),
        ]
        behavior = [[0.25, 0.0], [0.5, 0.0]]
        retrace = [[6.5, 9], [10.5, 5], [3, 21]]
        for cuda in BACKENDS:
            batch = RootBatch(SCORES, critic=CRITIC, counts=COUNTS, cuda=cuda)
            prepared = batch.prepare(use_visits=True)
            saved = batch.traces(**PATH, use_visits=True)
            shared = prepared.traces(**PATH)
            for (gamma, decay), expected in tree:
                options = {"gamma": gamma, "trace_decay": decay}
                self.assert_close(saved.run(**options), expected)
                self.assert_close(shared.run(**options), expected)
                self.assert_close(prepared.action_returns(**PATH, **options), expected)
            data = PATH | {"behavior": behavior}
            self.assert_close(batch.traces(**data, use_visits=True).run(), retrace)
            self.assert_close(prepared.traces(**data).run(), retrace)
            self.assert_close(prepared.action_returns(**data), retrace)

    def test_a_recorded_action_may_have_no_target_probability(self):
        for cuda in BACKENDS:
            batch = RootBatch([[1.0, 5.0]], critic=[[100.0, 7.0]], cuda=cuda)
            args = ([[2.0], [3.0]], [[1.0], [0.0]], [[0]])
            for behavior in (None, [[0.5]]):
                options = {"successors": [[0], [0]], "behavior": behavior}
                expected = [[9], [3]]
                self.assert_close(batch.traces(*args, **options).run(), expected)
                actual = batch.prepare().action_returns(*args, **options)
                self.assert_close(actual, expected)
            # The state target falls back to the expectation, not the action's 100.
            state = batch.vtrace([[2.0]], [[0.0]], [[0]], [[0.5]])
            self.assert_close(state.run(), [[7]])

    def test_state_traces_read_the_expected_critic(self):
        value = {"bootstrap": [[0.0], [4.0]]}
        row = {"bootstrap_roots": [[99], [0]]}
        matched = STEPS | value | {"behavior": [[0.5], [0.25]]}
        for cuda in BACKENDS:
            batch = RootBatch(SCORES, critic=CRITIC, counts=COUNTS, cuda=cuda)
            prepared = batch.prepare(use_visits=True)
            for source, rule in ((batch, {"use_visits": True}), (prepared, {})):
                trace = source.vtrace(**STEPS, **value, **rule)
                self.assert_close(trace.run(), [[6.5], [5.5]])
                self.assert_close(trace.run(gamma=0.5), [[3.25], [4.5]])
                self.assert_close(
                    source.vtrace(**STEPS, **row, **rule).run(), [[12], [11]]
                )
                centered = source.advantages(**matched, **rule)
                self.assert_close(centered.run(), [[-8], [1]])
                self.assert_close(centered.run(trace_decay=0.5), [[-8.5], [1]])
            self.assert_close(prepared.returns(**STEPS, **value), [[6.5], [5.5]])

    def test_prepared_roots_own_the_critic(self):
        for cuda in BACKENDS:
            critic = [list(row) for row in CRITIC]
            batch = RootBatch(SCORES, critic=critic, counts=COUNTS, cuda=cuda)
            critic[0][1] = critic[1][0] = 1e6
            prepared = batch.prepare(use_visits=True)
            self.assert_close(batch.values(), [20, -4])
            del batch, critic
            result = prepared.targets()
            self.assert_close(result.policy, [[0.5, 0.5], [0.25, 0.75]])
            self.assert_close(result.value, [15, 5])
            expected = [[10.375, 9], [8.75, 5], [3, 21]]
            self.assert_close(prepared.traces(**PATH).run(), expected)

    def test_cpu_workers_pair_each_row_with_its_critic(self):
        rows = 1025
        critic = [[float(i), -float(i)] for i in range(rows)]
        batch = RootBatch([[1.0, 3.0]] * rows, critic=critic)
        expected = [row[1] for row in critic]
        self.assert_close(batch.values(workers=4), expected)
        self.assert_close(batch.targets(workers=4).value, expected)
        self.assert_close(batch.prepare(workers=4).targets().value, expected)

    def test_bad_shapes_and_nonfinite_critics_are_rejected(self):
        q = [[1.0, 5.0], [2.0, 3.0]]
        shapes = ([], [[1.0, 2.0]], [[1.0], [2.0]], [[1.0, 2.0], [3.0]], [1.0, 2.0])
        for cuda in BACKENDS:
            for critic in (*shapes, [[1.0, 2.0, 3.0]] * 2, [["a", "b"]] * 2):
                with (
                    self.subTest(critic=critic),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    RootBatch(q, critic=critic, cuda=cuda)
            # Slot 0 has no greedy probability, but it is legal and may be recorded.
            for slot in (0, 1):
                for bad in (math.nan, math.inf, -math.inf):
                    critic = [[4.0, 4.0], [4.0, 4.0]]
                    critic[1][slot] = bad
                    with self.subTest(critic=critic), self.assertRaises(ValueError):
                        root_targets(q, critic=critic, cuda=cuda)

    def test_strided_arrays_are_copied(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        for cuda in BACKENDS:
            critic = np.array(CRITIC, dtype=np.float64)[:, ::-1].copy()
            batch = RootBatch(np.array(SCORES), critic=critic[:, ::-1], cuda=cuda)
            critic.fill(np.nan)
            result = batch.targets(arrays=True)
            np.testing.assert_allclose(result.value, [20.0, -4.0])
            self.assertFalse(result.value.flags.writeable)
            saved = RootBatch(SCORES, cuda=cuda).prepare()
            values = saved.critic_values(batch, arrays=True)
            self.assertFalse(values.flags.writeable)
            np.testing.assert_allclose(values, result.value)

    def test_cpu_views_hold_only_their_immutable_columns(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        saved = RootBatch(SCORES, counts=COUNTS).prepare(use_visits=True)
        old = saved.targets(arrays=True)
        other = saved.with_critic(RootBatch(CRITIC)).targets(arrays=True)
        del saved
        self.assertTrue(np.shares_memory(old.policy, other.policy))
        self.assertFalse(np.shares_memory(old.value, other.value))
        self.assertFalse(other.policy.flags.writeable)
        np.testing.assert_allclose(old.value, [4.0, 1.5])
        np.testing.assert_allclose(other.value, [15.0, 5.0])

    def test_evaluate_a_fixed_policy_without_selecting_again(self):
        for cuda in BACKENDS:
            selector = RootBatch(SCORES, counts=COUNTS, cuda=cuda)
            original = selector.prepare(use_visits=True)
            critic = RootBatch(SCORES, critic=CRITIC, cuda=cuda)
            separate = original.with_critic(critic)
            self.assertEqual(original.critic_values(critic), separate.targets().value)
            with self.assertRaises(TypeError):
                original.critic_values(critic, arrays=0)
            combined = RootBatch(
                SCORES, critic=CRITIC, counts=COUNTS, cuda=cuda
            ).prepare(use_visits=True)
            del selector, critic
            self.assertEqual(original.targets().value, [4.0, 1.5])
            self.assertEqual(separate.targets(), combined.targets())
            for path in [PATH, PATH | {"behavior": [[0.25, 0.0], [0.5, 0.0]]}]:
                self.assertEqual(
                    separate.action_returns(**path), combined.action_returns(**path)
                )
            with self.assertRaises(ValueError):
                separate.returns(**STEPS)
            live = STEPS | {"bootstrap": [[0.0], [4.0]]}
            self.assert_close(separate.returns(**live), [[6.5], [5.5]])
            self.assertEqual(separate.returns(**live), combined.returns(**live))
            self.assertEqual(
                separate.with_critic(RootBatch(SCORES, cuda=cuda)).targets(),
                original.targets(),
            )

    def test_keep_the_original_search_distribution_at_zero_budget(self):
        for cuda in BACKENDS:
            model = Table.from_columns(
                player=[0, 1],
                value=[[1.0, 3.0], [-2.0, 4.0]],
                legal=[[True, True]] * 2,
                priors=[[1.0, 2.0], [3.0, 1.0]],
                child=[[0, 0], [1, 1]],
                reward=[[[3.0, 2.0], [-1.0, 6.0]]] * 2,
                discount=[[0.0, 0.0]] * 2,
                cuda=cuda,
            )
            forest = model.search([0, 1], budget=0, retain_tree=True)
            result = forest.result()
            labels = forest.improved_decisions()
            self.assertEqual(labels.shape, (2, 2, 2))
            self.assertEqual(labels.targets().policy, result.improved)
            self.assertEqual(labels.targets().value, result.policy_value)
            reviewer = RootBatch(CRITIC, cuda=cuda)
            paired = labels.with_critic(reviewer)
            self.assertEqual(labels.critic_values(reviewer), paired.targets().value)
            self.assertEqual(paired.shape, (2, 2))
            self.assertEqual(paired.targets().policy, result.improved)
            self.assert_close(
                paired.targets().value,
                [
                    sum(p * q for p, q in zip(row, values, strict=True))
                    for row, values in zip(result.improved, CRITIC, strict=True)
                ],
            )
            full = model.search([0, 1], budget=8, retain_tree=True)
            teacher = full.decisions(root={"epsilon": 1.0})
            frozen = teacher.with_critic(RootBatch(CRITIC, cuda=cuda))
            del teacher, full, forest, model
            self.assert_close(frozen.targets().value, [15.0, 2.0])
            self.assertEqual(labels.targets().policy, result.improved)

    def test_critic_may_add_but_cannot_hide_supported_actions(self):
        for cuda in BACKENDS:
            selected = RootBatch(
                [[2.0, -1.0]], eligible=[[True, False]], cuda=cuda
            ).prepare()
            new = selected.with_critic(RootBatch([[7.0, 100.0]], cuda=cuda))
            with self.assertRaises(ValueError):
                selected.critic_values(
                    RootBatch([[7.0, 5.0]], eligible=[[False, True]], cuda=cuda)
                )
            with self.assertRaises(ValueError):
                selected.critic_values(RootBatch([[7.0]], cuda=cuda))
            with self.assertRaises(TypeError):
                selected.critic_values([[1.0, 2.0]])
            args = ([[2.0], [3.0]], [[1.0], [0.0]], [[1]])
            self.assertEqual(
                new.action_returns(*args, successors=[[0], [0]]), [[9.0], [3.0]]
            )
            with self.assertRaises(ValueError):
                selected.action_returns(*args, successors=[[0], [0]])
            with self.assertRaises(ValueError):
                selected.with_critic(
                    RootBatch([[1.0, 2.0]], eligible=[[False, True]], cuda=cuda)
                )
            wrong = RootBatch([[2.0], [1.0]], cuda=cuda)
            with self.assertRaises(ValueError):
                selected.with_critic(wrong)
            with self.assertRaises(TypeError):
                selected.with_critic([[1.0, 2.0]])
            if cuda is not None:
                with self.assertRaises(ValueError):
                    selected.with_critic(RootBatch([[1.0, 2.0]]))
                with self.assertRaises(ValueError):
                    RootBatch([[1.0, 2.0]]).prepare().with_critic(
                        RootBatch([[1.0, 2.0]], cuda=cuda)
                    )
