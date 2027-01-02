"""Sequential halving with fixed and changing candidate sets."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Prediction, Transition, search
from take_away import play, predict


class HalvingTest(unittest.TestCase):
    def test_adaptive_candidates_and_phase_boundaries(self):
        from arbolearn_jax._policy import _candidate_limit, _eliminations

        for budget in range(257):
            width = _candidate_limit(budget)
            self.assertLessEqual(width * (width - 1).bit_length(), budget)
            self.assertGreater((width + 1) * width.bit_length(), budget)
            for size in range(1, 34):
                # Independent dense sequence from the original round schedule.
                live = size
                widths = []
                while len(widths) < budget:
                    left = budget - len(widths)
                    k = max(1, budget // (max(1, (size - 1).bit_length()) * live))
                    for _ in range(min(k, (left + live - 1) // live)):
                        n = min(live, budget - len(widths))
                        widths.extend([n if widths and size > 2 else live] * n)
                    live = max(2, live // 2) if size > 2 else size
                expected = [
                    (i, w) for i, w in enumerate(widths) if i and w < widths[i - 1]
                ]
                self.assertEqual(_eliminations(size, budget), expected, (size, budget))

        root = predict(jnp.array([0, 1, 5, 8, 23]), jnp.zeros(5, jnp.int32), 17)
        for budget, count in [(0, 1), (16, 5), (128, 25)]:
            args = root, None, jax.random.key(19), partial(play, moves=17)
            auto = search(*args, budget=budget, candidates=None)
            fixed = search(*args, budget=budget, candidates=count)
            for a, b in zip(auto, fixed, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_reconsider_ties_can_replace_the_second_finalist(self):
        # The first round scores actions zero, two, one in that order. After another visit to zero its mean drops from 1 to 0.5. The new range makes one outrank two on equal counts.
        depth = jnp.zeros(4, jnp.int32)
        root = Prediction.from_logits(
            depth,
            depth,
            jnp.zeros((4, 1)),
            jnp.ones((4, 3), bool),
            jnp.tile(jnp.array([0.0, -2.8, 0.0]), (4, 1)),
        )

        def step(params, key, state, action):
            del params, key
            v = jnp.where(state == 0, 1.0 - 0.5 * action, 0.0).astype(root.value.dtype)
            legal = (state[:, None] == 0) & (jnp.arange(3) == 0)
            child = Prediction(
                state + 1, depth, v[:, None], legal, legal.astype(v.dtype)
            )
            return Transition(child, jnp.zeros_like(child.value), jnp.ones_like(v))

        run = partial(
            search, root, None, jax.random.key(0), step, budget=5, transform="gumbel"
        )
        fixed = run()
        counts = run(reconsider=True)
        np.testing.assert_array_equal(fixed.visits[0], [2, 1, 2])
        np.testing.assert_array_equal(counts.visits[0], [2, 2, 1])
        mixed = run(reconsider=True, row_budgets=jnp.array([0, 3, 4, 5]))
        np.testing.assert_array_equal(
            mixed.visits, [[0, 0, 0], [1, 1, 1], [2, 1, 1], [2, 2, 1]]
        )
        with self.assertRaises(ValueError):
            run(candidates=0, reconsider=True)
