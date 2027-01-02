"""Horizon storage, including rows that reuse a leaf while other rows expand."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Prediction, Transition, search
from take_away import play, predict


class HorizonTest(unittest.TestCase):
    def test_capacity_stops_at_the_smaller_of_the_tree_and_budget(self):
        from arbolearn_jax._tree import _node_capacity

        for actions in [1, 2, 3, 8, 65]:
            for width in [1, min(actions, 3), actions]:
                for depth in [0, 1, 2, 3, 10]:
                    full = 1 + width * sum(actions**i for i in range(depth))
                    for budget in [0, 1, 9, 256, 800]:
                        self.assertEqual(
                            _node_capacity(actions, width, depth, budget),
                            min(full, budget + 1),
                        )
        for depth in [None, 10**9]:
            for actions in [1, 2, 65]:
                self.assertEqual(_node_capacity(actions, 1, depth, 128), 129)

    def test_only_parents_reserve_states_or_outgoing_edges(self):
        from arbolearn_jax._tree import _empty

        legal = jnp.ones((2, 65), jnp.bool_)
        root = Prediction(
            {"memory": jnp.zeros((2, 256))},
            jnp.array([0, 1]),
            jnp.zeros((2, 2)),
            legal,
            legal.astype(jnp.float32),
        )
        for budget, depth, total, parents in [
            (800, 2, 265, 5),
            (100, 2, 101, 5),
            (800, 3, 801, 265),
            (64, 3, 65, 65),
            (32, None, 33, 33),
        ]:
            tree = _empty(root, 4, depth, budget)
            self.assertEqual(tree.nodes.state["memory"].shape, (2, parents, 256))
            self.assertEqual(tree.children.shape, (2, parents, 65))
            self.assertEqual(tree.nodes.priors.shape, tree.children.shape)
            self.assertEqual(tree.value.shape, (2, total, 2))
            self.assertEqual(tree.count.shape, (2, total))
            self.assertEqual(tree.free is None, parents == total)

    def test_sparse_candidates_and_cached_horizon_returns(self):
        # Include high slot numbers despite the short root list.
        legal = jnp.array([[True, False, True, True, True, True]] * 4)
        priors = jnp.array(
            [[0, 0, 0, 0, 1, 2], [0, 0, 3, 0, 4, 1], [2, 1, 0, 0, 0, 0], [1] * 6],
            jnp.float32,
        )
        rows = jnp.arange(4, dtype=jnp.int32)
        root = Prediction(
            rows,
            rows % 2,
            jnp.zeros((4, 2)),
            legal.at[2].set(rows[2] == jnp.arange(6)).at[3].set(False),
            priors,
        )

        def recurrent(params, key, state, action):
            del params, key
            q = 10 * state + action + 1
            child = root._replace(value=jnp.stack([q, -q], -1).astype(root.value.dtype))
            return Transition(child, jnp.ones((4, 2)), jnp.full(4, 0.5))

        for noise in [0.0, 1.0]:
            result = search(
                root,
                None,
                jax.random.key(9),
                recurrent,
                budget=80,
                candidates=2,
                max_depth=1,
                gumbel_scale=noise,
            )
            np.testing.assert_array_equal(result.visits.sum(-1), [80, 80, 0, 0])
            np.testing.assert_array_equal(result.action[2:], [2, -1])
            for row in [0, 1]:
                chosen = np.flatnonzero(result.visits[row])
                self.assertEqual(len(chosen), 2)
                q = (10 * row + chosen + 1) / 2
                np.testing.assert_allclose(
                    result.qvalues[row, chosen], np.stack([1 + q, 1 - q], -1)
                )

    def test_explicit_terminals_match_depth_limits_for_decisions_and_chance(self):
        # With the range transform a terminal and a horizon estimate use the same selection scores.
        for stochastic in [False, True]:

            def position(depth, code, stop_at, chance_nodes=stochastic):
                width = 3
                slots = jnp.arange(width)[None, :]
                chance = (code % 3 == 0) if chance_nodes else None
                priors = ((code[:, None] + slots) % 4 + 1).astype(jnp.float32)
                value = ((code % 7) - 3).astype(jnp.float32)
                return Prediction(
                    (depth, code),
                    code % 2,
                    jnp.stack([value, -value], -1),
                    (depth[:, None] < stop_at) & (slots <= (code % 4)[:, None]),
                    priors,
                    chance,
                )

            def step(stop_at, key, state, action):
                del key
                depth, code = state
                child = position(depth + 1, 3 * code + action + 1, stop_at)
                reward = jnp.stack([action, -action], -1).astype(jnp.float32)
                return Transition(child, reward, jnp.full(action.shape, 0.5))

            root = position(jnp.zeros(8, jnp.int32), jnp.arange(8, dtype=jnp.int32), 9)
            for candidates, depth, budget in [
                (0, 1, 97),
                (2, 1, 97),
                (0, 2, 97),
                (1, 3, 97),
                (2, 2, 97),
                # More rows fit in the final layer than the budget can reach.
                (0, 3, 16),
                (2, 2, 6),
            ]:
                options = {
                    "budget": budget,
                    "candidates": candidates,
                    "transform": "gumbel",
                    "rule": "uct",
                }
                key = jax.random.key(12)
                expected = search(root, depth, key, step, **options)
                found = search(root, 9, key, step, max_depth=depth, **options)
                for a, b in zip(expected, found, strict=True):
                    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

    def test_two_step_rows_can_stop_after_different_numbers_of_edges(self):
        # Every odd row ends after the first transition. The other rows need a second backup, including rewards from both steps for each player.
        ids = jnp.arange(9, dtype=jnp.int32)
        slots = jnp.arange(5)[None, :]
        for stochastic in [False, True]:

            def position(depth, total, chance=stochastic):
                done = (depth >= 2) | ((depth > 0) & (ids % 2 == 1))
                legal = ~done[:, None] & ((slots + total[:, None]) % 5 != 0)
                return Prediction(
                    (depth, total),
                    total % 3,
                    jnp.stack([total, -total, depth], -1).astype(jnp.float32),
                    legal,
                    jnp.ones_like(legal, dtype=jnp.float32),
                    total % 2 == 0 if chance else None,
                )

            def step(params, key, state, action):
                del params, key
                depth, total = state
                child = position(depth + 1, total + action)
                reward = jnp.stack([action, 2 * action, -total], -1)
                return Transition(
                    child,
                    reward.astype(jnp.float32),
                    jnp.full(total.shape, 0.5, jnp.float32),
                )

            root = position(jnp.zeros_like(ids), ids)
            args = (root, None, jax.random.key(65), step)
            opts = {"budget": 105, "candidates": 3, "gumbel_scale": 1.0}
            expected = search(*args, **opts)
            actual = search(*args, max_depth=2, **opts)
            for field in expected._fields:
                np.testing.assert_array_equal(
                    getattr(expected, field), getattr(actual, field), err_msg=field
                )

    def test_integer_options_fail_before_tracing_a_loop(self):
        root = predict(jnp.array([4]), jnp.array([0]))
        for name in ["budget", "candidates", "max_depth"]:
            for value in [True, 2.5]:
                options = {"budget": 2, name: value}
                with self.assertRaisesRegex(ValueError, name):
                    search(root, None, jax.random.key(1), play, **options)
        with self.assertRaisesRegex(ValueError, "budget"):
            search(root, None, jax.random.key(1), play, budget=2**31)

    def test_fixed_returns_allow_only_whole_rounds_between_cuts(self):
        from arbolearn_jax._policy import _eliminations

        for budget in [*range(2, 100), 128, 511, 800, 1024, 10_000]:
            for size in range(1, 70):
                used = min(size, budget)
                live = size
                for target, survivors in _eliminations(size, budget):
                    self.assertGreaterEqual(target, used)
                    self.assertEqual((target - used) % live, 0)
                    used, live = target, survivors
                self.assertLessEqual((budget - used) % live, 1)

    def test_one_step_halving_matches_individual_visits(self):
        # Include terminal rows, forced moves, a single positive prior, zero weights, ties, and a different live width in each row.
        slots = jnp.arange(14, dtype=jnp.int32)
        ids = jnp.arange(17, dtype=jnp.int32)
        legal = (slots[None, :] * 9 % 14) < ids[:, None]
        prior = ((3 * slots[None, :] + ids[:, None]) % 5).astype(jnp.float32)
        prior = prior.at[-2].set(0).at[-1].set(0).at[-1, -1].set(1)
        root = Prediction(
            {"ids": ids}, ids % 3, jnp.zeros((17, 3), jnp.float32), legal, prior
        )

        def step(params, key, state, action):
            del params
            noise = jax.random.randint(key, action.shape, 0, 4, dtype=jnp.int32)
            q = ((state["ids"] + action + noise) % 7 - 3).astype(jnp.float32)
            value = jnp.stack([q, -q, q / 2], axis=-1)
            child = root._replace(value=value, legal=jnp.zeros_like(legal))
            return Transition(child, value / 4, jnp.full(q.shape, 0.5, jnp.float32))

        for budget, scale in [(3, 0.0), (31, 1.0), (128, 0.0), (257, 1.0)]:
            args = (root, None, jax.random.key(97), step)
            opts = {"budget": budget, "candidates": 12, "gumbel_scale": scale}
            individual = search(*args, **opts)
            one_step = search(*args, max_depth=1, **opts)
            known = np.asarray(individual.visits) > 0
            for field in individual._fields:
                expected = np.asarray(getattr(individual, field))
                actual = np.asarray(getattr(one_step, field))
                if field == "qvalues":
                    # GPU reductions can round unvisited completions differently. Check each against a separate double-precision calculation below.
                    expected, actual = expected[known], actual[known]
                np.testing.assert_array_equal(
                    expected, actual, err_msg=f"{budget} {field}"
                )
            for result in (individual, one_step):
                self.check_completion(root, result)

    def check_completion(self, root, result):
        # Compute the weighted mean directly in float64, without centering, halving, or the device's reduction order.
        legal = np.asarray(root.legal)
        priors = np.where(legal, np.asarray(root.priors, np.float64), 0)
        priors = np.where(priors.sum(-1, keepdims=True) > 0, priors, legal)
        visits = np.asarray(result.visits)
        weights = np.where(visits > 0, priors, 0)
        mass = weights.sum(-1, keepdims=True)
        q = np.asarray(result.qvalues, np.float64)
        total = (weights[:, :, None] * q).sum(1)
        estimate = np.asarray(root.value, np.float64)
        mean = np.divide(total, mass, out=estimate.copy(), where=mass > 0)
        n = visits.sum(-1, keepdims=True)
        mixed = (estimate + n * mean) / (1 + n)
        expected = np.where(legal[:, :, None], mixed[:, None, :], 0)
        np.testing.assert_array_equal(q[~legal], 0)
        np.testing.assert_allclose(
            q[visits == 0],
            expected[visits == 0],
            rtol=0,
            atol=2 * np.finfo(np.float32).eps,
        )

    def test_ranking_tied_visits_matches_full_policy_completion(self):
        from arbolearn_jax._bandit import _Bandit
        from arbolearn_jax._policy import (
            _best,
            _Edges,
            _improve,
            _Noise,
            _rank_tied,
            _top,
        )

        rng = np.random.default_rng(175)
        shape = (256, 17)
        counts = rng.integers(0, 8, shape, dtype=np.int32)
        counts[:64, :] = 0
        counts[64:96, :] = 9
        counts[96:160, :4] = 2
        counts[96:160, 4:] += 3
        visits = jnp.asarray(counts)
        priors = jnp.asarray(rng.integers(0, 6, shape), jnp.float32)
        priors = priors.at[-1].set(0)
        priors /= jnp.maximum(priors.sum(-1, keepdims=True), 1)
        active = priors > 0
        fewest = jnp.where(active, visits, 100).min(-1, keepdims=True)
        tied = active & (visits == fewest)
        q = jnp.asarray(rng.normal(size=shape), jnp.float32)
        q = jnp.where(visits > 0, q, 0)
        values = jnp.linspace(-1e5, 1e5, shape[0], dtype=q.dtype)
        edges = _Edges(active, priors, visits, q, values)
        samples = jnp.arange(shape[0], dtype=jnp.int32)
        noise = (samples % 13).astype(q.dtype)
        tree = _Bandit(
            visits, q[:, :, None], _Noise(noise, samples, jnp.ones_like(noise))
        )
        logs = jnp.log(jnp.where(active, priors, 1))
        _, expected = _improve(tree, edges, "standardized", tied)
        actual = _rank_tied(tree, edges, tied, logs)
        np.testing.assert_array_equal(actual, expected)
        order = jnp.argsort(-priors, stable=True)
        width = jnp.maximum(tied.sum(-1) // 2, 1)
        for draw in (0, jax.random.gumbel(jax.random.key(17), shape, q.dtype)):
            np.testing.assert_array_equal(
                _best(actual + draw, tied, priors), _best(expected + draw, tied, priors)
            )
            np.testing.assert_array_equal(
                _top(tied, actual + draw, order, width),
                _top(tied, expected + draw, order, width),
            )

    def test_elimination_in_another_row_cannot_shrink_the_shortlist(self):
        from arbolearn_jax._policy import _top

        # The first row eliminates an action. The second keeps both candidates, even though only one is currently tied for fewest visits and has a finite score.
        mask = jnp.array([[True, True, True], [False, True, True]])
        scores = jnp.array([[3.0, 2.0, 1.0], [-jnp.inf, 1.0, -jnp.inf]])
        order = jnp.array([[0, 1, 2], [0, 1, 2]])
        actual = _top(mask, scores, order, jnp.array([2, 2]))
        np.testing.assert_array_equal(
            actual, [[True, True, False], [False, True, True]]
        )
