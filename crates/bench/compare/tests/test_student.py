"""Resident student fits against independent Othello replay and Adam scans."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

COMPARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPARE / "python"))
sys.path.insert(0, str(COMPARE / "training"))


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import jax
            import jax.numpy as jnp
            import numpy as np
            import othello_fit as net
            import replay_jax
            from othello_fit import student
        except ModuleNotFoundError as exc:
            if exc.name not in ("jax", "numpy"):
                raise
            raise unittest.SkipTest(
                f"optional package {exc.name} not installed"
            ) from exc

        cls.jax, cls.jnp, cls.np = jax, jnp, np
        cls.net, cls.replay, cls.student = net, replay_jax, student
        cls.params = jax.tree.map(
            lambda x: x.astype(jnp.float32), net.initialize(2, 1, seed=135)
        )
        obs = (jnp.arange(3 * 128).reshape(3, 8, 8, 2) % 5) == 0
        legal = jnp.arange(3)[:, None] != jnp.arange(net.SLOTS)
        policy = jax.nn.one_hot(jnp.arange(3) + 1, net.SLOTS, dtype=jnp.float32)
        cls.inputs = obs, legal, policy, ~obs, jnp.array([1, -1, 0], jnp.float32)
        cls.draws = np.array([[0, 1], [2, 0], [1, 2], [0, 2]], dtype=np.int32)
        cls.record = {"source": "roots", "rate": 0.001, "epsilon": 1e-5}

    def batches(self, source):
        value = self.draws if source == "roots" else 2 - self.draws
        rows = self.draws, value
        packed, _ = self.replay.prebatch(self.inputs, rows, source)
        return rows, packed, self.record | {"source": source}

    def test_whole_and_grouped_fits_follow_one_global_adam_trajectory(self):
        np, student = self.np, self.student
        original = student.export(self.params)
        for source in ("roots", "children"):
            rows, packed, record = self.batches(source)
            # Ordinary replay uses JAX's native powers. The student shares
            # the f32 integer powers and gradient guard of the control worker.
            init, train = self.net._trainer(source, record["epsilon"], combine=True)
            with self.jax.default_matmul_precision("highest"):
                final, history = train(init(self.params), self.inputs, rows)
                first, _ = train(
                    init(self.params), self.inputs, tuple(i[:1] for i in rows)
                )
            expected = student.export(final)
            prefix = student.export(first)
            baseline = None
            for width in (None, 1, 2, 4):
                with self.subTest(source=source, group_steps=width):
                    run = student.Student(self.params, packed, record, width)
                    params, losses = run.fit()
                    flat = student.export(params)
                    self.assertIsInstance(losses, np.ndarray)
                    self.assertEqual(losses.shape, (4,))
                    self.assertEqual(losses.dtype, np.float32)
                    np.testing.assert_allclose(losses, history, rtol=2e-5, atol=2e-5)
                    np.testing.assert_allclose(flat, expected, rtol=2e-5, atol=2e-5)
                    if baseline is None:
                        baseline = flat, losses
                    np.testing.assert_allclose(flat, baseline[0], atol=2e-6)
                    np.testing.assert_allclose(losses, baseline[1], atol=2e-6)
                    actual_first, first_loss = run.first()
                    np.testing.assert_allclose(actual_first, prefix, atol=2e-6)
                    np.testing.assert_allclose(first_loss, losses[0], atol=2e-6)
                    # Neither the audit nor donation may consume initial
                    # weights or leave history in a subsequent timed fit.
                    again, repeated = run.fit()
                    np.testing.assert_array_equal(repeated, losses)
                    np.testing.assert_array_equal(student.export(again), flat)
                    np.testing.assert_array_equal(student.export(self.params), original)
                    self.assertFalse(np.array_equal(original, flat))

    def test_groups_dispatch_before_one_loss_download_and_state_wait(self):
        jax = self.jax
        _, packed, record = self.batches("roots")
        run = self.student.Student(self.params, packed, record, 1)
        run.fit()
        advance, get, wait = run._advance, jax.device_get, jax.block_until_ready
        events = []

        def submit(state, group):
            events.append("submit")
            self.assertTrue(
                all(isinstance(x, jax.Array) for x in jax.tree.leaves(group))
            )
            return advance(state, group)

        def download(losses):
            events.append("losses")
            self.assertEqual([x.shape for x in losses], [(1,)] * 4)
            return get(losses)

        def finish(state):
            events.append("ready")
            self.assertEqual(len(state), 4)
            return wait(state)

        with (
            patch.object(run, "_advance", submit),
            patch.object(jax, "device_get", download),
            patch.object(jax, "block_until_ready", finish),
            patch.object(jax, "device_put", side_effect=AssertionError("upload")),
        ):
            params, _ = run.fit()
        self.assertEqual(events, ["submit"] * 4 + ["losses", "ready"])
        self.assertTrue(all(isinstance(x, jax.Array) for x in jax.tree.leaves(params)))

    def test_untimed_trace_keeps_adam_state_and_exports_before_donation(self):
        np, student = self.np, self.student
        for source in ("roots", "children"):
            _, packed, record = self.batches(source)
            for width in (1, 2, 4):
                with self.subTest(source=source, width=width):
                    model = student.Student(self.params, packed, record, width)
                    snapshots = list(model.trace())
                    self.assertEqual(len(snapshots), 4 // width)
                    params, losses = model.fit()
                    np.testing.assert_allclose(
                        np.concatenate([y for _, y in snapshots]), losses, atol=2e-5
                    )
                    np.testing.assert_allclose(
                        snapshots[-1][0], student.export(params), atol=2e-5
                    )
                    # An earlier snapshot must remain readable after later
                    # groups have consumed the donated state.
                    if width == 1:
                        first, _ = model.first()
                        np.testing.assert_allclose(snapshots[0][0], first, atol=2e-5)

    def test_teacher_targets_rotate_once_and_preserve_values_and_holdout(self):
        from training_record import training_views

        np = self.np
        rows, baseline, record = self.batches("children")
        data = record | {"augmentation": "d4"}
        test = object()
        teacher = np.zeros((3, 65), np.float32)
        teacher[np.arange(3), [8, 16, 24]] = 0.75
        teacher[:, 64] = 0.25
        with patch.object(
            self.replay, "prepare", return_value=(self.inputs, rows, test)
        ) as prepare:
            packed, holdout, _ = self.student.prepare(self.net, data, teacher)
            prepare.assert_called_once_with(self.net, record)
            self.assertIs(holdout, test)
            self.assertEqual(data["augmentation"], "d4")
            prepare.reset_mock()
            plain, _, _ = self.student.prepare(self.net, record)
            prepare.assert_called_once_with(self.net, record)
        original = (*self.inputs[:2], teacher, *self.inputs[3:])
        views, indices = training_views(data, original, rows)
        expected, _ = self.replay.prebatch(views, indices, "children")
        for actual, wanted in zip(packed, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        for actual, wanted in zip(plain, baseline, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(packed[3], baseline[3])
        np.testing.assert_array_equal(packed[2][..., 64], 0.25)

    def test_reject_invalid_teacher_distributions(self):
        np = self.np
        policy = np.asarray(self.inputs[2])
        malformed = [policy[1:], policy.astype(bool), policy * 0.5]
        for entry in (np.nan, np.inf, -0.01):
            bad = policy.copy()
            bad[0, 1] = entry
            malformed.append(bad)
        illegal = policy.copy()
        illegal[0, :2] = [0.75, 0.25]
        for bad in [*malformed, illegal]:
            with (
                self.subTest(bad=bad[0, :2]),
                self.assertRaisesRegex(ValueError, "teacher"),
            ):
                self.student._teacher(bad, self.inputs[1])

    def test_reject_incompatible_layout_schedule_and_optimizer(self):
        student = self.student.Student
        _, packed, record = self.batches("roots")
        for width in (False, 0, 1.0, -1, 3, 5):
            with (
                self.subTest(width=width),
                self.assertRaisesRegex(ValueError, "group_steps"),
            ):
                student(self.params, packed, record, width)
        for change in (
            {"rate": 0.002},
            {"epsilon": None},
            {"beta1": 0.99},
            {"beta2": 0.98},
            {"weight_decay": 0.1},
            {"policy_decay": 0.25},
            {"amsgrad": True},
            {"source": "invalid"},
            {"source": "tree"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                student(self.params, packed, record | change)
        for wrong in (
            tuple(x[:0] for x in packed),
            (*packed[:3], packed[3][1:]),
            (packed[0].astype(bool), *packed[1:]),
            (packed[0], packed[1][..., :64], *packed[2:]),
        ):
            with self.assertRaises(ValueError):
                student(self.params, wrong, record)
        with self.jax.disable_jit(), self.assertRaisesRegex(ValueError, "require JIT"):
            student(self.params, packed, record)

    def test_nonfinite_loss_in_an_early_group_is_never_discarded(self):
        _, packed, record = self.batches("roots")
        broken = (packed[0], packed[1].at[0, 0].set(False), *packed[2:])
        run = self.student.Student(self.params, broken, record, 2)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            run.fit()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            run.first()

    def test_finite_loss_with_overflowing_squared_gradient_fails(self):
        jnp, np = self.jnp, self.np
        _, packed, record = self.batches("roots")
        # Zero heads keep both predictions finite. The feature magnitude
        # still gives the policy matrix gradients above sqrt(f32::MAX).
        stem, blocks, policy, value = self.params
        params = (
            jnp.ones_like(stem),
            self.jax.tree.map(jnp.ones_like, blocks),
            jnp.zeros_like(policy),
            jnp.zeros_like(value),
        )
        packed = (jnp.full_like(packed[0], 1e22), *packed[1:])
        row = tuple(x[0] for x in packed)
        loss = self.net.objective(params, None, row, "roots", combine=True)
        self.assertTrue(np.isfinite(loss))
        run = self.student.Student(params, packed, record)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            run.fit()


if __name__ == "__main__":
    unittest.main()
