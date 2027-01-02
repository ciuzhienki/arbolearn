"""Changing the units of a finite prediction must not lose its influence."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from arbolearn_jax import Prediction, Transition, search


def step(params, key, state, action):
    del params, key
    sign = jnp.where(action == 0, -1, 1)
    values = (state * sign)[:, None]
    priors = jnp.ones((len(action), 2), state.dtype)
    child = Prediction(state, jnp.zeros_like(action), values, priors > 0, priors)
    return Transition(child, jnp.zeros_like(values), jnp.ones_like(state))


def with_chance(*args):
    result = step(*args)
    flags = jnp.zeros_like(result.child.player, dtype=jnp.bool_)
    return result._replace(child=result.child._replace(chance=flags))


class ScaleTest(unittest.TestCase):
    def test_opposite_predictions_keep_their_standardized_scores(self):
        dtype = jnp.asarray(0.0).dtype
        maximum = jnp.finfo(dtype).max
        units = jnp.array([1, 1e10, 2 * np.sqrt(maximum), maximum], dtype)
        priors = jnp.ones((len(units), 2), dtype)
        roots = Prediction(
            units,
            jnp.zeros(units.shape, jnp.int32),
            jnp.zeros((len(units), 1), dtype),
            priors > 0,
            priors,
        )
        # Two predictions at +/-u above zero yield a noise scale of u / sqrt(2).
        high = 1 / (1 + np.exp(-2 * np.sqrt(2)))
        for depth, recurrent in ((None, step), (1, step), (2, with_chance)):
            with self.subTest(depth=depth):
                start = roots
                if recurrent is with_chance:
                    start = roots._replace(
                        chance=jnp.zeros_like(units, dtype=jnp.bool_)
                    )
                result = search(
                    start, None, jax.random.key(1), recurrent, budget=2, max_depth=depth
                )
                np.testing.assert_array_equal(result.visits, 1)
                np.testing.assert_allclose(result.improved[:, 1], high, rtol=1e-6)
                np.testing.assert_array_equal(result.action, 1)
                np.testing.assert_array_equal(result.value, 0)
                np.testing.assert_allclose(
                    result.policy_value[:, 0] / units, 2 * high - 1, rtol=1e-6
                )

    def test_switching_units_keeps_earlier_samples_and_skips_padding(self):
        from arbolearn_jax._policy import _Noise

        dtype = jnp.asarray(0.0).dtype
        maximum = jnp.finfo(dtype).max
        threshold = 2.0 ** (int(jnp.finfo(dtype).maxexp) // 2 - 17)

        @jax.jit
        def estimate(child, parent, record):
            noise = _Noise.empty(3, dtype)
            noise = noise.observe(jnp.ones_like(record), child, jnp.zeros_like(parent))
            noise = noise.observe(record, child, parent)
            gain = noise.scale(jnp.full(3, 5.0, dtype))
            return noise.samples, gain * (child * noise.units)

        count, scale = estimate(
            jnp.array([threshold, maximum, 2.0], dtype),
            jnp.array([-threshold, -maximum, maximum], dtype),
            jnp.array([True, True, False]),
        )
        np.testing.assert_array_equal(count, [2, 2, 1])
        # The first two rows have residuals [u, 2u]. The last has only [u].
        np.testing.assert_allclose(scale, [2.0, 2.0, np.sqrt(10)], rtol=1e-6)

    def test_large_sample_counts_do_not_overflow_the_variance_denominator(self):
        from arbolearn_jax._policy import _Noise

        data = jnp.array([2**30], jnp.int32)
        noise = _Noise(data.astype(jnp.float32), data, jnp.ones(1, jnp.float32))
        np.testing.assert_allclose(noise.scale(jnp.array([2.0])), 2.0, rtol=1e-6)

    def test_constant_targets_across_uniform_widths(self):
        from arbolearn_jax._backup import _root_values

        # Different legal widths in a single batch. The last few bits in the sum of the probabilities can turn a finite target into infinity.
        dtype = jnp.asarray(0.0).dtype
        maximum = jnp.finfo(dtype).max
        widths = jnp.arange(2, 131)
        legal = jnp.arange(130) < widths[:, None]
        batch = len(widths)
        policy = legal.astype(dtype) / widths[:, None]
        value = jnp.broadcast_to(
            jnp.array([maximum, -maximum, 0.75], dtype), (batch, 3)
        )
        q = jnp.where(legal[:, :, None], value[:, None, :], 0)
        for chance in (None, jnp.ones(batch, jnp.bool_)):
            with self.subTest(chance=chance is not None):
                root = Prediction(
                    widths, jnp.zeros_like(widths), value, legal, policy, chance
                )
                mean, target, _ = jax.jit(_root_values)(
                    q, root, legal.astype(jnp.int32), policy
                )
                np.testing.assert_allclose(mean / value, 1, rtol=1e-6)
                np.testing.assert_allclose(target / value, 1, rtol=1e-6)

    def test_broad_mixtures_do_not_overflow_their_support(self):
        from arbolearn_jax._policy import _mixed

        dtype = jnp.asarray(0.0).dtype
        maximum = jnp.finfo(dtype).max
        widths = jnp.arange(2, 131)
        legal = jnp.arange(130) < widths[:, None]
        # Fewer than 2^31 visits overall, large enough to round n/(1+n) to one for float32.
        visits = legal.astype(jnp.int32) * (2**23)
        values = jnp.array([maximum, -maximum], dtype)
        q = jnp.where(legal[:, :, None], values, 0)
        roots = jnp.zeros((len(widths), 2), dtype)
        mixed = jax.jit(_mixed)(roots, q, visits, visits)
        n = (np.arange(2, 131) * 2**23)[:, None].astype(float)
        np.testing.assert_allclose(
            mixed / values, np.broadcast_to(n / (1 + n), mixed.shape), rtol=1e-6
        )

    def test_opposite_extremes_do_not_overflow_before_the_blend(self):
        from arbolearn_jax._policy import _mixed

        dtype = jnp.asarray(0.0).dtype
        maximum = jnp.finfo(dtype).max
        widths = jnp.arange(2, 131)
        legal = jnp.arange(130) < widths[:, None]
        visits = legal.astype(jnp.int32)
        values = jnp.array([maximum, -maximum], dtype)
        q = jnp.where(legal[:, :, None], values, 0)
        roots = jnp.broadcast_to(-values, (len(widths), 2))
        mixed = jax.jit(_mixed)(roots, q, visits, visits)
        n = np.arange(2, 131)[:, None]
        expected = np.broadcast_to((n - 1) / (n + 1), mixed.shape)
        np.testing.assert_allclose(mixed / values, expected, rtol=2e-6)
