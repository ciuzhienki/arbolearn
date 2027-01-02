"""Device search checks. Run `unittest` discovery from this directory."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Prediction, Transition, search
from take_away import play, predict


class SearchTest(unittest.TestCase):
    def test_uct_support_is_uniform_only_for_labels(self):
        root = Prediction(
            jnp.arange(3),
            jnp.zeros(3, jnp.int32),
            jnp.zeros((3, 2)),
            jnp.ones((3, 3), bool),
            jnp.tile(jnp.array([1.0, 9.0, 0.0]), (3, 1)),
        )

        def step(params, key, state, action):
            del params, key, state
            child = root._replace(legal=jnp.zeros_like(root.legal))
            x = jnp.array([-1.0, 2.0, 4.0])[action]
            return Transition(child, jnp.stack([x, -x], axis=1), jnp.zeros(3))

        def run(candidates):
            return search(
                root,
                None,
                jax.random.key(0),
                step,
                budget=3,
                row_budgets=jnp.array([0, 2, 3]),
                rule="uct",
                candidates=candidates,
            )

        result = run(0)
        self.assertEqual(int(result.action[0]), 1)
        np.testing.assert_allclose(result.improved[0], [1 / 3] * 3)
        np.testing.assert_array_equal(result.visits[1], [1, 1, 0])
        np.testing.assert_allclose(result.qvalues[1, 2], [1 / 3, -1 / 3])
        self.assertGreater(float(result.improved[2, 2]), 0.5)
        np.testing.assert_array_equal(run(3).improved[:, 2], 0)

    def test_against_rust_tree(self):
        # Search::step(1), uniform zero estimates, Noise::Zero, and no keys or bounds.
        # Five actions exercise an odd candidate set, elimination, and a partial round.
        cases = [
            ("tracking", 16, 1, [12, 13, 2, 2, 2], 1 / 32, [0, 1, 0, 0, 0]),
            ("tracking", 0, 0, [8, 8, 6, 5, 4], -3 / 32, [0.5, 0.5, 0, 0, 0]),
            ("puct", 4, 1, [12, 13, 3, 3, 0], 1 / 32, [0, 1, 0, 0, 0]),
            ("puct", 0, 0, [8, 8, 6, 5, 4], -3 / 32, [0.5, 0.5, 0, 0, 0]),
            ("uct", 0, 0, [7, 7, 6, 6, 5], -5 / 32, [0.5, 0.5, 0, 0, 0]),
        ]
        piles = jnp.array([0, 1, 8, 8, 2])
        root = predict(piles, jnp.array([0, 0, 0, 1, 1]), 5)
        recur = partial(play, moves=5)
        for rule, width, action, visits, value, policy in cases:
            with self.subTest(rule=rule, candidates=width):
                result = search(
                    root,
                    None,
                    jax.random.key(0),
                    recur,
                    budget=31,
                    rule=rule,
                    candidates=width,
                )
                np.testing.assert_array_equal(result.visits.sum(-1), [0, 0, 31, 31, 31])
                np.testing.assert_array_equal(result.action, [-1, 0, action, action, 1])
                np.testing.assert_array_equal(result.visits[2:4], [visits, visits])
                np.testing.assert_allclose(
                    result.value[2:4], [[value, -value], [-value, value]]
                )
                np.testing.assert_allclose(result.improved[2:4], [policy, policy])
                np.testing.assert_array_equal(result.improved[0], 0)
                np.testing.assert_array_equal(result.improved[1], [1, 0, 0, 0, 0])

    def test_zero_budget_masks_and_ties(self):
        # With x64 enabled these weights have a wider range than the float32 values.
        dtype = jnp.asarray(1.0).dtype
        peak = jnp.finfo(dtype).max
        root = predict(jnp.full(4, 3), jnp.zeros(4, jnp.int32), 3)._replace(
            priors=jnp.array(
                [[0, -1, 12], [2, 5, 5], [0, 0, 0], [peak, 0, peak]], dtype
            ),
            legal=jnp.array([[True, True, False]] + [[True] * 3] * 3),
        )
        result = search(root, None, jax.random.key(0), partial(play, moves=3), budget=0)
        np.testing.assert_array_equal(result.action, [0, 1, 0, 0])
        np.testing.assert_array_equal(result.visits, 0)
        np.testing.assert_allclose(
            result.improved,
            [[0.5, 0.5, 0], [2 / 12, 5 / 12, 5 / 12], [1 / 3] * 3, [0.5, 0, 0.5]],
        )

    def test_half_precision_and_batch_padding_never_apply_an_illegal_move(self):
        def estimate(stones, player):
            prediction = predict(stones, player)
            return prediction._replace(
                value=prediction.value.astype(jnp.float16),
                priors=prediction.legal.astype(jnp.int32),
            )

        def recurrent(params, key, state, action):
            del params, key
            stones, player = state
            # Any invalid padding would contaminate the result of an active row.
            illegal = jnp.any((action < 0) | (action >= stones))
            child = estimate(stones - action - 1, 1 - player)
            reward = jnp.full_like(child.value, jnp.where(illegal, 1000, 0))
            return Transition(child, reward, jnp.ones_like(stones))

        root = estimate(jnp.array([0, 1, 2, 8]), jnp.zeros(4, jnp.int32))
        result = search(root, None, jax.random.key(1), recurrent, budget=64)
        self.assertEqual(result.value.dtype, jnp.float32)
        np.testing.assert_array_equal(result.visits.sum(-1), [0, 0, 64, 64])
        self.assertTrue(np.all(np.abs(result.value) <= 1))

    def test_shape_and_rule_errors(self):
        root = predict(jnp.array([3, 4]), jnp.zeros(2, jnp.int32))
        for bad in (
            root._replace(value=root.value[:, 0]),
            root._replace(player=root.player[:, None]),
            root._replace(state=(root.player[:1],)),
            root._replace(priors=root.priors[:, :1]),
        ):
            with self.assertRaises(ValueError):
                search(bad, None, jax.random.key(0), play, budget=1)
        with self.assertRaises(TypeError):
            search(
                root._replace(legal=root.priors),
                None,
                jax.random.key(0),
                play,
                budget=1,
            )
        for options in ({"budget": -1}, {"budget": 1, "rule": "unknown"}):
            with self.assertRaises(ValueError):
                search(root, None, jax.random.key(0), play, **options)

    def test_backup_uses_the_mover_at_each_depth(self):
        # The first row terminates one ply earlier. Its return must stay intact while the second row moves back through the extra edge.
        def prediction(depth, end):
            terminal = depth >= end
            legal = jnp.broadcast_to(~terminal[:, None], (2, 2))
            value = jnp.array([[1.0, 2.0, 3.0], [1.0, 4.0, 0.0], [4.0, 8.0, 12.0]])
            return Prediction(
                (depth, end), depth, value[jnp.where(terminal, 2, depth)], legal, legal
            )

        def recurrent(params, key, state, action):
            del key
            depth, end = state
            first = depth == 0
            reward = jnp.where(
                first[:, None], jnp.array([2.0, -1.0, 5.0]), params[action]
            )
            return Transition(
                prediction(depth + 1, end), reward, jnp.where(first, 0.5, 0.25)
            )

        root = prediction(jnp.array([0, 0]), jnp.array([1, 2]))
        rewards = jnp.array([[5.0, -2.0, 1.0], [-2.0, 4.0, 2.0]])
        result = search(
            root,
            rewards,
            jax.random.key(5),
            recurrent,
            budget=5,
            rule="uct",
            c=0,
            candidates=1,
        )
        # At the second decision, the returns are (6, 0, 4) and (-1, 6, 5).
        # Player 1 tries both, then repeats the second twice.
        np.testing.assert_array_equal(result.visits, [[5, 0], [5, 0]])
        expected = np.array([[21, 17, 58], [13, 8, 37.5]]) / 6
        np.testing.assert_allclose(result.value, expected, rtol=1e-6)

    def test_discounted_three_player_terminal_reused(self):
        # Player 2 prefers action 1. Both actions lead to identical terminal values.
        root = Prediction(
            {"id": jnp.array([0])},
            jnp.array([2]),
            jnp.array([[1.0, 0.0, 0.0]]),
            jnp.array([[True, True, False]]),
            jnp.array([[0.0, 1.0, 3.0]]),
        )

        def recurrent(rewards, key, state, action):
            del key
            terminal = root._replace(
                state={"id": state["id"] + 1},
                legal=jnp.zeros_like(root.legal),
                value=jnp.array([[4.0, 0.0, -2.0]]),
            )
            return Transition(terminal, rewards[action], jnp.array([0.5]))

        rewards = jnp.array([[3.0, -1.0, 0.0], [0.0, 2.0, 5.0]])
        result = search(
            root,
            rewards,
            jax.random.key(4),
            recurrent,
            budget=9,
            rule="uct",
            c=0,
            candidates=0,
        )
        np.testing.assert_array_equal(result.visits, [[1, 8, 0]])
        np.testing.assert_array_equal(result.action, [1])
        np.testing.assert_allclose(result.value, [[2.2, 1.5, 3.1]], rtol=1e-6)
        np.testing.assert_array_equal(result.improved, [[0, 1, 0]])

    def test_chance_roots_use_probabilities_not_visit_frequencies(self):
        root = Prediction(
            jnp.arange(4),
            jnp.zeros(4, jnp.int32),
            jnp.tile(jnp.array([[2.0, -2.0]]), (4, 1)),
            jnp.array([[1, 1], [1, 0], [1, 1], [0, 0]], jnp.bool_),
            jnp.tile(jnp.array([[3, 1]]), (4, 1)),
            jnp.array([True, True, False, True]),
        )

        def recurrent(params, key, state, action):
            del params, key, state
            child = root._replace(
                value=jnp.full_like(root.value, 2),
                legal=jnp.zeros_like(root.legal),
                chance=jnp.zeros_like(root.chance),
            )
            reward = jnp.array([[4.0, 0.0], [0.0, 8.0]])[action]
            return Transition(child, reward, jnp.full(4, 0.5))

        result = search(
            root, None, jax.random.key(1), recurrent, budget=3, candidates=1
        )
        np.testing.assert_array_equal(result.action, [-1, -1, 0, -1])
        np.testing.assert_array_equal(result.visits, [[2, 1], [3, 0], [3, 0], [0, 0]])
        np.testing.assert_allclose(result.improved[:2], [[0.75, 0.25], [1, 0]])
        np.testing.assert_allclose(
            result.policy_value, [[4, 3], [5, 1], [5, 1], [2, -2]]
        )
        np.testing.assert_allclose(result.qvalues[0], [[5, 1], [1, 9]])
        np.testing.assert_array_equal(result.qvalues[1, 1], 0)
        # The first row has mean 3/4 * (5, 1) + 1/4 * (1, 9) = (4, 3).
        np.testing.assert_allclose(
            result.value, [[3.5, 1.75], [4.25, 0.25], [4.25, 0.25], [2, -2]]
        )

    def test_afterstate_revises_earlier_returns_at_a_decision(self):
        root = Prediction(
            jnp.array([0]),
            jnp.array([0]),
            jnp.zeros((1, 2)),
            jnp.ones((1, 2), jnp.bool_),
            jnp.array([[1.0, 0.0]]),
            jnp.array([False]),
        )

        def recurrent(params, key, depth, action):
            del params, key
            first = depth == 0
            child = root._replace(
                state=depth + 1,
                chance=first,
                value=jnp.where(first[:, None], jnp.array([[6.0, 7.0]]), 0.0),
                legal=first[:, None] & root.legal,
                priors=jnp.array([[3.0, 1.0]]),
            )
            reward = jnp.where(
                first[:, None],
                jnp.array([1.0, 0.0]),
                jnp.array([[4.0, 0.0], [0.0, 8.0]])[action],
            )
            return Transition(child, reward, jnp.where(first, 0.5, 1.0))

        result = search(root, None, jax.random.key(0), recurrent, budget=4, rule="uct")
        np.testing.assert_array_equal(result.visits, [[4, 0]])
        # After three outcomes the afterstate value is ((6, 7) + 3 * (3, 2)) / 4.
        np.testing.assert_allclose(result.value, [[2.3, 1.3]], rtol=1e-6)

    def test_gumbel_draw_is_reused_and_not_part_of_the_target(self):
        key = jax.random.key(42)
        root = predict(jnp.full(32, 5), jnp.zeros(32, jnp.int32), 4)
        root = root._replace(
            priors=jnp.tile(jnp.array([[1.0, 2.0, 0.0, 3.0]]), (32, 1))
        )
        draws = jax.random.gumbel(
            jax.random.split(key)[0], root.priors.shape, root.value.dtype
        )
        expected = jnp.argmax(jnp.log(root.priors) + draws, axis=1)
        for budget in (0, 2):
            result = search(
                root,
                None,
                key,
                partial(play, moves=4),
                budget=budget,
                candidates=2,
                gumbel_scale=1.0,
            )
            np.testing.assert_array_equal(result.action, expected)
            np.testing.assert_array_equal(result.visits[:, 2], 0)
            np.testing.assert_allclose(result.improved, root.priors / 6, rtol=1e-6)

        # Both candidates lose equally. A more optimistic unvisited move is outside the shortlist and must not erase the draw through rounding.
        def lose(params, key, state, action):
            child = root._replace(legal=jnp.zeros_like(root.legal))
            return Transition(child, -jnp.ones_like(root.value), jnp.zeros_like(action))

        for budget in (2, 3):
            result = search(
                root, None, key, lose, budget=budget, candidates=2, gumbel_scale=1.0
            )
            np.testing.assert_array_equal(result.action, expected)
            np.testing.assert_array_equal(result.visits.max(-1), budget - 1)

    def test_gumbel_transform_scales_only_over_legal_slots(self):
        root = predict(jnp.array([2]), jnp.array([0]), 3)
        result = search(
            root,
            None,
            jax.random.key(1),
            partial(play, moves=3),
            budget=2,
            transform="gumbel",
        )
        # Legal edge values are 0 and 1. The top edge has exp((50 + 1) * 0.1) times the weight.
        p = 1 / (1 + np.exp(5.1))
        np.testing.assert_allclose(result.improved, [[p, 1 - p, 0]], rtol=1e-6)

    def test_invalid_options_and_inconsistent_chance_layout(self):
        root = predict(jnp.array([4]), jnp.array([0]))
        for options in (
            {"transform": "other"},
            {"gumbel_scale": -1.0},
            {"gumbel_scale": 1.0, "candidates": 0},
        ):
            with self.assertRaises(ValueError):
                search(root, None, jax.random.key(0), play, budget=1, **options)
        for flag in (jnp.array([True]), jnp.array([1]), jnp.zeros(2, jnp.bool_)):
            with self.assertRaisesRegex(ValueError, "chance"):
                search(
                    root._replace(chance=flag), None, jax.random.key(1), play, budget=1
                )

    def test_gumbel_and_backup_with_opposite_extremes(self):
        # Both the value range and a repeated sum exceed the range of the data type.
        value = jnp.zeros((1, 1), jnp.float32)
        priors = jnp.ones((1, 2), jnp.float32)
        limit = jnp.finfo(value.dtype).max
        root = Prediction((), jnp.array([0]), value, priors > 0, priors)

        def step(params, key, state, action):
            child = root._replace(
                legal=jnp.zeros_like(root.legal),
                value=jnp.where(action[:, None] == 0, limit, -limit),
            )
            return Transition(child, value, jnp.ones_like(action))

        result = search(
            root, None, jax.random.key(0), step, budget=3, transform="gumbel"
        )
        np.testing.assert_array_equal(result.visits, [[2, 1]])
        small = 1 / (1 + np.exp(5.2))
        np.testing.assert_allclose(result.improved, [[1 - small, small]], rtol=1e-6)
        np.testing.assert_allclose(result.value / limit, [[0.25]], rtol=1e-6)
        self.assertTrue(np.isfinite(result.policy_value).all())

    def test_repeated_visits_average_opposite_extremes_on_one_edge(self):
        value = jnp.zeros((1, 1), jnp.float32)
        limit = jnp.finfo(value.dtype).max
        priors = jnp.ones((1, 2), jnp.float32)
        root = Prediction(jnp.array([0]), jnp.array([0]), value, priors > 0, priors)

        def step(params, key, depth, action):
            child = root._replace(
                state=depth + 1,
                legal=root.legal & (depth == 0)[:, None],
                value=jnp.where(depth[:, None] == 0, limit, -limit),
            )
            return Transition(child, value, jnp.ones_like(action))

        result = search(root, None, jax.random.key(0), step, budget=2, candidates=1)
        np.testing.assert_array_equal(result.visits, [[2, 0]])
        np.testing.assert_array_equal(result.qvalues, 0)
        np.testing.assert_array_equal(result.value, 0)
        np.testing.assert_allclose(result.improved, [[0.5, 0.5]])

    def test_constant_returns_preserve_priors_in_single_precision(self):
        # A one-ulp difference can dominate either transform when there is no noise.
        values = jnp.array([[0.91], [0.68], [-0.86]], jnp.float32)
        priors = jnp.tile(jnp.array([[3.0, 2.0]], jnp.float32), (3, 1))
        root = Prediction((), jnp.zeros(3, jnp.int32), values, priors > 0, priors)

        def terminal(params, key, state, action):
            child = params._replace(legal=jnp.zeros_like(params.legal))
            return Transition(
                child, jnp.zeros_like(values), jnp.ones_like(values[:, 0])
            )

        for flags in (None, jnp.zeros(3, jnp.bool_)):
            start = root._replace(chance=flags)
            for budget, transform in ((1, "standardized"), (13, "gumbel")):
                with self.subTest(chance=flags is not None, budget=budget):
                    result = search(
                        start,
                        start,
                        jax.random.key(0),
                        terminal,
                        budget=budget,
                        transform=transform,
                    )
                    np.testing.assert_allclose(result.improved, priors / 5, rtol=1e-6)
                    np.testing.assert_array_equal(
                        result.qvalues, jnp.repeat(values[:, None], 2, axis=1)
                    )
                    np.testing.assert_array_equal(result.action, 0)

    def test_unvisited_actions_use_the_mixed_value_for_all_players(self):
        root = predict(jnp.array([2]), jnp.array([0]), 3)._replace(
            priors=jnp.array([[1.0, 2.0, 3.0]])
        )
        result = search(root, None, jax.random.key(0), partial(play, moves=3), budget=1)
        np.testing.assert_array_equal(result.visits, [[0, 1, 0]])
        np.testing.assert_allclose(result.value, [[0.5, -0.5]])
        np.testing.assert_allclose(result.policy_value, [[1.0, -1.0]])
        np.testing.assert_allclose(result.qvalues, [[[0.5, -0.5], [1, -1], [0, 0]]])

    def test_logits_mask_extremes_and_empty_rows(self):
        root = Prediction.from_logits(
            (),
            jnp.zeros(3, jnp.int32),
            jnp.zeros((3, 1)),
            jnp.array(
                [[True, True, False], [True, False, True], [False, False, False]]
            ),
            jnp.array([[-1000, -1001, 9000], [-jnp.inf, 0, -jnp.inf], [2, 1, 0]]),
        )
        result = search(root, None, jax.random.key(1), play, budget=0)
        p = 1 / (1 + np.exp(-1.0))
        np.testing.assert_allclose(
            result.improved, [[p, 1 - p, 0], [0.5, 0, 0.5], [0, 0, 0]], rtol=1e-6
        )
        np.testing.assert_array_equal(result.action, [0, 0, -1])

    def test_horizon_reuses_predictions_across_mixed_depths(self):
        def predict_depth(depth):
            legal = jnp.broadcast_to((depth < jnp.array([1, 99]))[:, None], (2, 2))
            return Prediction(
                depth, jnp.zeros_like(depth), depth[:, None] * 2.0, legal, legal
            )

        def step(params, key, depth, action):
            del params, key, action
            child = predict_depth(depth + 1)
            return Transition(child, jnp.ones((2, 1)), jnp.full(2, 0.5))

        root = predict_depth(jnp.zeros(2, jnp.int32))
        result = search(
            root, None, jax.random.key(0), step, budget=5, candidates=1, max_depth=2
        )
        np.testing.assert_array_equal(result.visits, [[5, 0], [5, 0]])
        np.testing.assert_allclose(result.value, [[10 / 6], [2.0]], rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "max_depth"):
            search(root, None, jax.random.key(0), step, budget=2, max_depth=0)
