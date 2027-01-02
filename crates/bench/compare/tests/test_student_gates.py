"""Check a frozen ReLU derivative against simple analytic gradients."""

import sys
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(COMPARE / x) for x in ("python", "training")]

from audits.activation import build


class ReLUAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import jax
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name not in ("jax", "numpy"):
                raise
            raise unittest.SkipTest(f"missing {exc.name}") from exc
        cls.np, cls.jax = np, jax

    def test_only_derivatives_change_at_zero(self):
        np = self.np
        f = build(lambda w, x, relu: (relu(w) * x).sum())
        a = np.array([-1e-6, 1, 0], np.float32)
        b = np.array([1e-6, 1, 1e-6], np.float32)
        out = f(a, b, np.array([3, 1, -4], np.float32))
        self.assertEqual(out["sites"], [3])
        self.assertEqual(out["flips"], [2])
        self.assertEqual(out["at_zero"], [1])
        for tag in ("a", "b"):
            self.assertEqual(out[f"control_{tag}_l2"], 0)
            self.assertEqual(out[f"switch_{tag}_l2"], 5)
        self.assertEqual(out["loss_a"], 1.0)
        self.assertAlmostEqual(out["loss_b"], 1.0 - 1e-6, places=6)
        self.assertEqual(out["delta_l2"], 5.0)
        self.assertEqual(out["common_a_l2"], 0.0)
        self.assertEqual(out["common_b_l2"], 0.0)

    def test_continuous_sensitivity_survives_reusing_gates(self):
        f = build(lambda w, x, relu: (relu(w * x) ** 2).sum())
        a = self.np.array([1.5], self.np.float32)
        out = f(a, 2 * a, 2.0)
        self.assertEqual(out["flips"], [0])
        for key in ("delta_l2", "common_a_l2", "common_b_l2"):
            self.assertEqual(out[key], 12)

    def test_reject_missing_gates_mismatched_or_nonfinite_params(self):
        a = self.np.ones(2, self.np.float32)
        with self.assertRaises(ValueError):
            build(lambda w, x, relu: w.sum())(a, a, None)
        f = build(lambda w, x, relu: relu(w).sum())
        for b in (a[:1], (a,), a.astype(self.np.float64), a * self.np.inf):
            with self.assertRaises(ValueError):
                f(a, b, None)

    def test_residual_graph_reuses_combined_examples_and_next_row(self):
        import othello_fit as net
        from othello_fit.gates import probe
        from training_record import flatten

        np, jax = self.np, self.jax
        params = net.initialize(2, 1)
        weights = flatten(jax.device_get(params))
        work = {
            "width": 2,
            "blocks": 1,
            "steps": 3,
            "batch": 2,
            "augmentation": None,
            "separate_values": True,
        }
        data = {"width": 2, "blocks": 1, "source": "separate"}
        obs = np.zeros((3, 2, 8, 8, 2), np.float32)
        obs[1, :, :, 1, :] = 1
        legal = np.ones((3, 2, 65), bool)
        pi = np.zeros(legal.shape, np.float32)
        pi[:, :, 0] = 1
        examples = obs, legal, pi, np.zeros((3, 2), np.float32), obs
        f = probe(examples, data)
        result = f(work, 1, weights, weights)
        self.assertEqual(result["update"], 2)
        self.assertEqual(result["flips"], [0] * 3)
        self.assertEqual(result["sites"], [4 * 8 * 8 * 2] * 3)
        self.assertEqual(result["delta_l2"], 0)
        expected = net.objective(
            params, None, tuple(x[1] for x in examples), "separate", combine=True
        )
        self.assertAlmostEqual(result["loss_b"], float(expected), places=5)
        for step in (0, 3):
            with self.assertRaises(ValueError):
                f(work, step, weights, weights)


if __name__ == "__main__":
    unittest.main()
