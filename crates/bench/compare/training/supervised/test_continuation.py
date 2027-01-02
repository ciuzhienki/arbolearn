"""CPU checks for the optional JAX continuation. Use JAX_PLATFORMS=cpu."""

import importlib.util
import unittest

if importlib.util.find_spec("jax") is not None:
    import continuation as worker
    import jax
    import numpy as np
    from _fixture import fixture
    from test_panel import replay


def sample(objective):
    # Vary the targets and both projections. Repeating a constant gradient
    # would leave several clock and ordering mistakes unobservable.
    data = replay(objective, "tiny")
    data["spec"].update(group=True, seed=8205)
    rng = np.random.default_rng(8205)
    data["weights"] = rng.normal(0, 0.12, data["weights"].shape).astype("f")
    for i, (_, row) in enumerate(data["train"]):
        if objective == "mse":
            row[:] = rng.normal(size=len(row))
        else:
            row[:] = np.roll(row, i % len(row))
    return {k: data[k] for k in ("spec", "weights", "train", "eval_x", "eval_y")}


@unittest.skipUnless(importlib.util.find_spec("jax"), "optional JAX comparison")
class Continuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "cpu":
            raise unittest.SkipTest("run the continuation check with JAX_PLATFORMS=cpu")
        cls.data = sample("soft")
        cls.spec = cls.data["spec"]
        cls.report = worker.execute(cls.data)

    def test_fixture_and_complete_report(self):
        r = self.report
        self.assertEqual((r["case"], r["seed"], r["mode"]), ("soft-tiny", 8205, "jax"))
        self.assertEqual(r["jax"]["fixture"], fixture(self.data)[0])
        self.assertEqual(r["jax"]["precision"], "highest")
        self.assertTrue(r["jax"]["checked_gradients"])
        self.assertFalse(r["jax"]["powi"])
        self.assertEqual(len(r["times_ns"]), 34)
        self.assertTrue(all(t > 0 for t in r["times_ns"]))
        self.assertGreater(r["setup_ns"], 0)
        self.assertEqual(len(r["losses"]), 1090)
        self.assertTrue(np.isfinite(r["losses"]).all())
        self.assertEqual(
            [(s["step"], s["clock"]) for s in r["checks"]],
            [(33, 33), (129, 129), (1089, 1089), (1090, None)],
        )
        for s in r["checks"]:
            self.assertEqual(len(s["weights"]), len(self.data["weights"]))
            self.assertEqual(len(s["moments"]), 2 * len(s["weights"]))
            scores = np.asarray(s["scores"]).reshape(512, 3)
            self.assertEqual(
                s["quality"], np.mean(scores.argmax(1) == self.data["eval_y"].argmax(1))
            )

    def test_matches_existing_short_worker(self):
        _, arrays = fixture(self.data)
        run = worker.peer.build(self.spec, arrays, False, jax.devices()[0])
        for step, snapshot in zip((33, 129), self.report["checks"][:2], strict=True):
            initial = run(step, 1, True)
            np.testing.assert_array_equal(
                self.report["losses"][:step], initial["traces"][0]
            )
            np.testing.assert_array_equal(snapshot["weights"], initial["params"])
            np.testing.assert_array_equal(
                snapshot["scores"], np.ravel(initial["scores"])
            )

    def test_one_uninterrupted_scan_has_the_same_adam_state(self):
        _, arrays = fixture(self.data)
        p = worker.peer.prepare(self.spec, arrays, False, jax.devices()[0])
        state, _ = p.advance(p.initial(), p.sequence[0])
        state, values = worker.peer.advance_group(p.scan, state, p.packed(1089))
        np.testing.assert_array_equal(values, self.report["losses"][1:1089])
        for s in self.report["checks"][-2:]:
            if s["step"] == 1090:
                state, value = p.advance(state, p.sequence[0])
                self.assertEqual(value, self.report["losses"][-1])
            params, first, second, clock = jax.device_get(state)
            self.assertEqual(int(clock), s["step"])
            np.testing.assert_array_equal(
                s["weights"], np.concatenate([a.ravel() for a in params])
            )
            np.testing.assert_array_equal(
                s["moments"], np.concatenate([a.ravel() for a in (*first, *second)])
            )

    def test_mae_and_hard_class_accuracy(self):
        for objective in ("mse", "ce"):
            data = sample(objective)
            last = worker.execute(data)["checks"][-1]
            z = np.asarray(last["scores"]).reshape(512, 3)
            y = data["eval_y"]
            expected = (
                np.mean(abs(z - y))
                if objective == "mse"
                else np.mean(z.argmax(1) == y.argmax(1))
            )
            self.assertEqual(last["quality"], expected)

    def test_rejects_wrong_boundary_and_mixed_objective(self):
        for change in ({"group": False}, {"objective": "joint"}):
            with self.assertRaises(ValueError):
                worker.execute(self.data | {"spec": self.spec | change})


if __name__ == "__main__":
    unittest.main()
