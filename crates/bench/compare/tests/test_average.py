"""Optional JAX oracle. Compare one scan with independent Adam iterates."""

import sys
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPARE / "python"))
sys.path.insert(0, str(COMPARE / "training"))


class AverageTest(unittest.TestCase):
    def setUp(self):
        try:
            import jax
            import jax.numpy as jnp
            import numpy as np
            import othello_fit as net
        except ModuleNotFoundError as exc:
            if exc.name not in ("jax", "numpy"):
                raise
            self.skipTest(f"optional package {exc.name} not installed")

        self.jax, self.jnp, self.np, self.net = jax, jnp, np, net

    def test_schedule_is_a_positive_float32_rate_per_update(self):
        jnp, net = self.jnp, self.net
        for rate in (0.0, -1.0, float("nan"), float("inf"), 1e-50, 1e50):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "float32"):
                net._trainer("roots", rates=(rate,))
        batches = (jnp.zeros((3, 1), dtype=jnp.int32),) * 2
        for n in (0, 2, 4):
            _, train = net._trainer("roots", rates=(0.001,) * n)
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "per update"):
                train(None, None, batches)

    def test_decoupled_policy_update_precedes_the_average(self):
        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        rates = (0.125, 0.0625)
        start = net.initialize(2, 1)
        x = jnp.zeros((1, 8, 8, 2))
        legal = jnp.ones((1, net.SLOTS), dtype=bool)
        data = x, legal, legal / net.SLOTS, x, jnp.ones((1,))
        batches = (jnp.zeros((2, 1), dtype=jnp.int32),) * 2
        for d in (-1, 8.5, float("nan"), float("inf"), 1e-120, 1e120):
            with self.subTest(decay=d), self.assertRaisesRegex(ValueError, "float32"):
                net._trainer("roots", rates=rates, policy_decay=d)
        for decay, factor in ((0.0, 1.0), (4.0, 7 / 16)):
            init, train = net._trainer(
                "roots", rates=rates, samples=(True, True), policy_decay=decay
            )
            actual, _ = train(init(start), data, batches)
            expected = (*start[:2], start[2] * factor, start[3])
            for a, b in zip(
                jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
            ):
                np.testing.assert_allclose(a, b, atol=1e-7)

        # A nonzero gradient checks which iterate the shrinkage uses.
        data = (x + 1, *data[1:])
        results = []
        for decay in (0.0, 4.0):
            init, step, read = net._updates("roots", None, rates, policy_decay=decay)
            (_, state), loss = step(
                (0, init(start)), data, tuple(i[0] for i in batches)
            )
            results.append((read(state), loss))
        (plain, raw), (shrunk, loss) = results
        np.testing.assert_array_equal(raw, loss)
        self.assertFalse(np.array_equal(plain[2], start[2]))
        np.testing.assert_allclose(shrunk[2], plain[2] - 0.5 * start[2], atol=1e-7)
        for i in (0, 1, 3):
            for a, b in zip(
                jax.tree.leaves(plain[i]), jax.tree.leaves(shrunk[i]), strict=True
            ):
                np.testing.assert_array_equal(a, b)

    def test_samples_do_not_change_live_updates(self):
        from replay import average_mask

        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        start = net.initialize(2, 1)
        x = jnp.ones((1, 8, 8, 2))
        legal = jnp.ones((1, net.SLOTS), dtype=bool)
        data = x, legal, legal / net.SLOTS, x, jnp.ones((1,))
        batches = (jnp.zeros((6, 1), dtype=jnp.int32),) * 2
        flags = average_mask(6, 3, 2)
        init, step, params = net._updates("roots", None)
        carry = (0, init(start))
        checkpoints, losses = [], []
        for take, row in zip(flags, zip(*batches, strict=True), strict=True):
            carry, loss = step(carry, data, row)
            losses.append(loss)
            if take:
                checkpoints.append(params(carry[1]))
        expected = jax.tree.map(lambda *x: np.mean(x, axis=0), *checkpoints)
        init, train = net._trainer("roots", samples=flags)
        result, observed = train(init(start), data, batches)
        np.testing.assert_allclose(observed, losses, atol=2e-6)
        for x, y in zip(
            jax.tree.leaves(result), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(x, y, atol=2e-6)
        with self.assertRaisesRegex(ValueError, "per update"):
            train(init(start), data, tuple(x[:-1] for x in batches))

    def test_combined_predictions_and_gradients_keep_the_head_rows(self):
        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        params = net.initialize(2, 1, seed=7113)
        x = jax.random.normal(jax.random.key(29), (5, 8, 8, 2))
        legal = jnp.ones((2, net.SLOTS), dtype=bool).at[0, 3].set(False)

        def loss(params, combine):
            if combine:
                logits, values = net.predict(params, x[:2], legal, value_input=x[2:])
            else:
                logits, _ = net.predict(params, x[:2], legal)
                _, values = net.predict(params, x[2:], None)
            result = jnp.where(legal, logits, 0).mean() + values.mean()
            return result, (logits, values)

        evaluate = jax.value_and_grad(loss, has_aux=True)
        with jax.default_matmul_precision("highest"):
            separate = evaluate(params, False)
            combined = evaluate(params, True)
        for a, b in zip(
            jax.tree.leaves(separate), jax.tree.leaves(combined), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)

    def test_mixed_loss_uses_policy_rows_for_the_root_critic(self):
        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        initial = net.initialize(2, 1, seed=6376)
        x = jax.random.normal(jax.random.key(29), (5, 8, 8, 2))
        legal = jnp.ones((3, net.SLOTS), dtype=bool).at[2, 3].set(False)
        policy = legal / legal.sum(-1, keepdims=True)
        roots = jnp.array([0.7, -0.1, -0.4])
        extra = jnp.array([-1.0, 1.0])
        p, v = jnp.array([2, 0, 1]), jnp.array([0, 1, 0])
        weight = 0.25
        data = (x[:3], legal, policy, x[3:], extra, (roots, weight))

        def independent(weights):
            logits, y = net.predict(weights, x[:3], legal)
            _, z = net.predict(weights, x[3:], None)
            ce = -jnp.sum(jax.nn.log_softmax(logits) * policy, axis=-1)
            return jnp.mean(
                ce[p]
                + weight * ((y - roots) ** 2)[p]
                + (1 - weight) * ((z - extra) ** 2)[v]
            )

        with jax.default_matmul_precision("highest"):
            expected = jax.value_and_grad(independent)(initial)
            for combine in (True, False):

                def loss(params, combine=combine):
                    return net.objective(
                        params, data, (p, v), "children", combine=combine
                    )

                actual = jax.value_and_grad(loss)(initial)
                for a, b in zip(
                    jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
                ):
                    np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
            with self.assertRaisesRegex(ValueError, "separate"):
                net.objective(initial, data, (p, v), "roots")

    def test_masked_categorical_extremes_and_gradients(self):
        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        peak = np.finfo(np.float32).max
        logits = jnp.asarray([[peak, -peak, 0], [-peak, -peak, 1], [0, 0, 1]])
        mask = jnp.asarray([[True, True, False]] * 3)
        target = jnp.asarray([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])
        loss = jax.jit(net._policy_loss)
        np.testing.assert_allclose(
            loss(logits, mask, target), [0, np.log(2), 0], atol=1e-6
        )
        grad = jax.grad(lambda x: loss(x, mask, target).sum())(logits)
        np.testing.assert_allclose(
            grad, [[0, 0, 0], [-0.5, 0.5, 0], [0, 0, 0]], atol=1e-6
        )
        for bad in (-np.inf, np.inf, np.nan):
            self.assertTrue(np.isnan(loss(logits.at[0, 2].set(bad), mask, target)[0]))
        self.assertTrue(np.isnan(loss(logits, mask.at[2].set(False), target)[2]))
        forbidden = target.at[0, 2].set(1)
        empty = mask.at[2].set(False)
        np.testing.assert_array_equal(
            np.isnan(loss(logits, empty, forbidden)), [True, False, True]
        )
        grad = jax.grad(lambda x: loss(x, empty, forbidden).sum())(logits)
        np.testing.assert_allclose(
            grad, [[0, 0, 0], [-0.5, 0.5, 0], [0, 0, 0]], atol=1e-6
        )

    def test_repeat_spread_tracks_interior_extrema_without_keeping_every_fit(self):
        import replay_jax

        np = self.np
        params = self.jax.device_get(self.net.initialize(2, 1, seed=117))
        rows = [(0.0, 2.0), (8.0, -7.0), (-6.0, 5.0), (1.0, -3.0)]

        def runs():
            for i, (a, b) in enumerate(rows):
                current = (
                    *params[:2],
                    np.full_like(params[2], a),
                    np.full_like(params[3], b),
                )
                yield i + 1.0, current, np.asarray([i, i + 2, i + 1], np.float32)

        full = np.stack([replay_jax.flatten(p) for _, p, _ in runs()])
        for export in (True, False):
            stats = replay_jax.FitHistory(runs(), 2, export=export)
            self.assertEqual(stats.first_spread, np.abs(full - full[0]).max())
            self.assertEqual(stats.last_spread, np.abs(full - full[-1]).max())
            np.testing.assert_array_equal(stats.flat, full[-1])
            self.assertEqual(stats.times, [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(stats.warm, [2.5, 3.5, 4.5])
            if export:
                np.testing.assert_array_equal(stats.exports, full[1:])
            else:
                self.assertEqual(stats.exports, [])

    def test_prepared_and_indexed_schedules_share_the_same_updates(self):
        import replay_jax

        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        start = net.initialize(2, 1, seed=325)
        obs = (jnp.arange(3 * 128).reshape(3, 8, 8, 2) % 5) == 0
        legal = jnp.arange(3)[:, None] != jnp.arange(net.SLOTS)
        data = (
            obs,
            legal,
            legal / legal.sum(-1, keepdims=True),
            ~obs,
            jnp.asarray([1.0, -1, 0]),
        )
        labels = jnp.asarray([-0.45, 0.5, -0.25])
        p = jnp.asarray([[0, 1], [2, 0]])
        with jax.default_matmul_precision("highest"):
            for source, mixed in [
                ("roots", False),
                ("children", False),
                ("tree", True),
            ]:
                rows = p, p if source == "roots" else 2 - p
                inputs = (*data, (labels, jnp.asarray(0.3))) if mixed else data
                packed, prep = replay_jax.prebatch(inputs, rows, source)
                self.assertGreater(prep, 0.0)
                self.assertEqual(packed[0].dtype, jnp.float32)
                self.assertTrue(all(len(x) == 2 for x in packed))
                outputs = []
                for x, y, step in [
                    (inputs, rows, False),
                    (None, packed, True),
                    (None, packed, False),
                ]:
                    with self.subTest(source=source, step=step, prepared=x is None):
                        runs = replay_jax.timed_fits(
                            net,
                            source,
                            start,
                            x,
                            y,
                            2,
                            1e-5,
                            time_loss=True,
                            combine=True,
                            stepwise=step,
                        )
                        fit = replay_jax.FitHistory(runs, 1)
                        self.assertEqual(len(fit.times), 2)
                        self.assertEqual(fit.losses.shape, (2,))
                        outputs.append(np.r_[fit.flat, fit.losses])
                for output in outputs[1:]:
                    np.testing.assert_allclose(output, outputs[0], rtol=2e-5, atol=2e-5)

    def test_checkpoint_and_losses_must_be_finite(self):
        import replay_jax

        jnp = self.jnp

        class Trainer:
            @staticmethod
            def _trainer(*args, **kwargs):
                return lambda x: x, lambda state, x, rows: (state, x)

        for weights, loss, fail in [
            (1.0, float("inf"), "losses"),
            (float("nan"), 0.0, "checkpoint"),
        ]:
            runs = replay_jax.timed_fits(
                Trainer,
                "roots",
                jnp.asarray([weights]),
                jnp.asarray([loss]),
                (),
                1,
                1e-5,
                time_loss=True,
            )
            with self.assertRaisesRegex(ValueError, fail):
                list(runs)

    def test_transfer_timer_and_first_update_audit(self):
        import replay_jax

        jax, jnp, np, net = self.jax, self.jnp, self.np, self.net
        start = net.initialize(2, 1, seed=702)
        x = jnp.ones((1, 8, 8, 2))
        legal = jnp.ones((1, net.SLOTS), dtype=bool)
        data = x, legal, legal / net.SLOTS, -x, jnp.ones((1,))
        rows = (jnp.zeros((2, 1), dtype=jnp.int32),) * 2
        opts = net, "children", start, data, rows
        eps = 1e-5
        with jax.default_matmul_precision("highest"):
            first = replay_jax.audit_step(*opts, eps, True)
            init, train = net._trainer("children", eps, combine=True)
            expected, _ = train(init(start), data, tuple(x[:1] for x in rows))
            np.testing.assert_allclose(
                first, replay_jax.flatten_device(expected), atol=2e-5
            )
            outputs = []
            for host, stepwise in [
                (True, False),
                (False, False),
                (True, True),
                (False, True),
            ]:
                runs = replay_jax.timed_fits(
                    *opts,
                    1,
                    eps,
                    rates=(0.0001, 0.001),
                    samples=(True, True),
                    combine=True,
                    time_host=host,
                    stepwise=stepwise,
                    policy_decay=1.0,
                )
                [(elapsed, fitted, history)] = runs
                self.assertGreater(elapsed, 0.0)
                leaves = jax.tree.leaves((fitted, history))
                self.assertTrue(all(isinstance(x, np.ndarray) for x in leaves))
                outputs.append(leaves)
            for kwargs in [{"rates": (0.001,)}, {"samples": (True,)}]:
                with self.assertRaisesRegex(ValueError, "per update"):
                    list(replay_jax.timed_fits(*opts, 1, eps, stepwise=True, **kwargs))
        for a, *others in zip(*outputs, strict=True):
            for b in others:
                np.testing.assert_allclose(a, b, atol=2e-5)
