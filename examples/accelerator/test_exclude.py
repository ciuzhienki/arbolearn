"""A per-root exclusion is independent of legal actions at later positions."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Prediction, Transition, search
from arbolearn_jax._inputs import _normalize, _restrict


def _position():
    rows = jnp.arange(8, dtype=jnp.int32)
    priors = jnp.asarray(
        [
            [4, 3, 2, 1],
            [0, 0, 0, 2],
            [4, 1, 0, 0],
            [8, 4, 2, 2],
            [6, 0, 1, 1],
            [6, 2, 0, 0],
            [1, 6, 1, 0],
            [0, 0, 0, 0],
        ],
        jnp.float32,
    )
    mask = jnp.array(
        [
            [1, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 1],
            [1, 0, 1, 0],
        ],
        jnp.bool_,
    )
    value = jnp.full((8, 1), 0.25, jnp.float32)
    legal = jnp.ones_like(mask) & (rows[:, None] != 7)
    chance = (rows >= 4) & (rows <= 6)
    return Prediction(rows, jnp.zeros_like(rows), value, legal, priors, chance), mask


def _finish(params, key, state, action):
    del params, key
    root, _ = _position()
    child = root._replace(
        state=state,
        value=action[:, None].astype(jnp.float32),
        legal=jnp.zeros_like(root.legal),
        chance=jnp.zeros_like(root.chance),
    )
    return Transition(
        child, jnp.zeros_like(child.value), jnp.ones_like(child.value[:, 0])
    )


class ExclusionTest(unittest.TestCase):
    def test_mask_needs_one_boolean_per_root_action(self):
        root, mask = _position()
        for invalid in (False, mask[0], mask[:, :1], mask.T):
            with self.assertRaisesRegex(ValueError, "exclude"):
                search(
                    root, None, jax.random.key(2), _finish, budget=1, exclude=invalid
                )
        with self.assertRaisesRegex(TypeError, "exclude"):
            search(
                root,
                None,
                jax.random.key(2),
                _finish,
                budget=1,
                exclude=mask.astype(jnp.int32),
            )

    def test_decisions_preserve_prior_mass_and_chance_conditions_on_the_support(self):
        root, mask = _position()
        restricted = _restrict(_normalize(root), mask)
        np.testing.assert_array_equal(
            restricted.priors,
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0.5, 0.5],
                [0, 0.25, 0.125, 0.125],
                [0, 0, 0.5, 0.5],
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
            ],
        )
        np.testing.assert_array_equal(
            restricted.legal.sum(-1), [0, 1, 2, 3, 3, 0, 1, 0]
        )

    def test_forced_empty_and_chance_rows_share_a_batch(self):
        root, mask = _position()
        counts = jnp.array([12, 12, 10, 0, 12, 12, 7, 12], jnp.int32)
        for depth, cap, rule in [
            (1, None, "tracking"),
            (2, 0, "puct"),
            (None, 0, "uct"),
        ]:
            with self.subTest(depth=depth, cap=cap, rule=rule):
                out = search(
                    root,
                    None,
                    jax.random.key(17),
                    _finish,
                    budget=12,
                    row_budgets=counts,
                    exclude=mask,
                    candidates=cap,
                    rule=rule,
                    max_depth=depth,
                )
                np.testing.assert_array_equal(
                    out.visits.sum(-1), [0, 0, 10, 0, 12, 0, 7, 0]
                )
                np.testing.assert_array_equal(
                    np.asarray(out.action)[[0, 1, 3]], [-1, 1, 1]
                )
                self.assertIn(int(out.action[2]), [2, 3])
                np.testing.assert_array_equal(out.action[4:], -1)
                np.testing.assert_array_equal(out.visits[4], [0, 0, 6, 6])
                np.testing.assert_array_equal(out.visits[6], [0, 7, 0, 0])
                # A UCT readout assigns equal reference mass to the three
                # surviving moves. The original prior still picks action 1.
                expected = [0, 0.5, 0.25, 0.25]
                if rule == "uct":
                    expected = [0, 1 / 3, 1 / 3, 1 / 3]
                np.testing.assert_array_equal(out.improved[3], np.float32(expected))
                for field in (out.visits, out.qvalues, out.improved):
                    np.testing.assert_array_equal(
                        np.asarray(field)[np.asarray(mask)], 0
                    )
                for row in (0, 5, 7):
                    np.testing.assert_array_equal(out.improved[row], 0)
                    np.testing.assert_array_equal(out.qvalues[row], 0)
                    np.testing.assert_array_equal(out.value[row], root.value[row])
                    np.testing.assert_array_equal(
                        out.policy_value[row], root.value[row]
                    )

    def test_root_mask_does_not_follow_the_search_to_a_child(self):
        def prediction(state):
            legal = (state[:, None] == 0) | (
                (state[:, None] == 1) & (jnp.arange(3) == 0)
            )
            weights = jnp.array([4.0, 2.0, 1.0], jnp.float32)
            return Prediction(
                state,
                jnp.zeros_like(state),
                jnp.zeros((1, 1), jnp.float32),
                legal,
                weights * legal,
            )

        def step(params, key, state, action):
            del params, key
            reward = jnp.where((state == 1) & (action == 0), 2, 0)
            return Transition(
                prediction(state + 1),
                reward[:, None].astype(jnp.float32),
                jnp.ones(1, jnp.float32),
            )

        root = prediction(jnp.zeros(1, jnp.int32))
        out = search(
            root,
            None,
            jax.random.key(0),
            step,
            budget=3,
            candidates=1,
            max_depth=2,
            exclude=jnp.array([[True, False, False]]),
        )
        np.testing.assert_array_equal(out.visits, [[0, 3, 0]])
        np.testing.assert_allclose(out.qvalues[0, 1], [4 / 3], rtol=1e-6)

    def test_masked_bulk_rounds_match_individual_visits(self):
        def finish(params, key, state, action):
            child, reward, discount = _finish(params, key, state, action)
            return Transition(child._replace(chance=None), reward, discount)

        root, mask = _position()
        root = root._replace(chance=None)
        counts = jnp.array([31, 31, 19, 30, 0, 1, 17, 31], jnp.int32)
        for budgets, cap in [(counts, None), (None, 3)]:
            with self.subTest(cap=cap):
                args = root, None, jax.random.key(71), finish
                options = {
                    "exclude": mask,
                    "budget": 31,
                    "candidates": cap,
                    "gumbel_scale": 1.0,
                    "row_budgets": budgets,
                }
                individual = search(*args, **options)
                bulk = search(*args, **options, max_depth=1)
                np.testing.assert_array_equal(bulk.visits[:2], 0)
                np.testing.assert_array_equal(bulk.visits[7], 0)
                np.testing.assert_array_equal(bulk.action[:2], [-1, 1])
                for a, b in zip(individual, bulk, strict=True):
                    if jnp.issubdtype(a.dtype, jnp.integer):
                        np.testing.assert_array_equal(a, b)
                    else:
                        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

    def test_different_masks_share_an_executable(self):
        root, mask = _position()
        args = root, None, jax.random.key(3), _finish
        options = {"budget": 12, "candidates": 3, "gumbel_scale": 1.0, "max_depth": 1}

        @jax.jit
        def run(exclude):
            return search(*args, **options, exclude=exclude)

        compiled = run.lower(mask).compile()
        actual = compiled(jnp.zeros_like(mask))
        default = search(*args, **options)
        for x, y in zip(actual, default, strict=True):
            np.testing.assert_array_equal(x, y)
        excluded = compiled(mask)
        np.testing.assert_array_equal(np.asarray(excluded.visits)[np.asarray(mask)], 0)
        np.testing.assert_array_equal(excluded.action[:2], [-1, 1])


if __name__ == "__main__":
    unittest.main()
