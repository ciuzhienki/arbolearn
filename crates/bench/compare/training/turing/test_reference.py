"""Standalone oracle checks. Requires NumPy only. It runs without a worker or an archived trace."""

import unittest

import numpy as np
from accuracy_review import compare_repeat, differences, pair
from confirm_review import break_even
from reference import gradient, layers, pack, replay


class StartupTests(unittest.TestCase):
    def test_first_fit_replaces_one_warm_fit(self):
        start = {"setup_ns": {"rust": 9}, "first_ns": {"train": {"rust": 6}}}
        self.assertEqual(break_even(start, 5, 10), 2)
        self.assertEqual(break_even(start, 5, 9), 3)
        self.assertEqual(break_even(start, 7, 15), 1)
        self.assertIsNone(break_even(start, 10, 10))
        self.assertIsNone(break_even(start, 11, 10))


class TraceComparison(unittest.TestCase):
    def test_repeat_preserves_signed_zeros_and_parameters_but_allows_new_timings(self):
        fit = {"values": [[0.0]], "losses": [0.0], "times_ns": [1]}
        old = {
            "header": {"setup_ns": 1, "weights": [1.0]},
            "warmup": fit,
            "fit": fit,
            "model": {"target": [0.0]},
            "quality": {},
        }
        new = dict(
            old, header=dict(old["header"], setup_ns=2), fit=dict(fit, times_ns=[2])
        )
        compare_repeat({"a": old}, {"a": new})
        for change in (
            {"fit": dict(fit, values=[[-0.0]])},
            {"model": {"target": [1.0]}},
            {"header": {"setup_ns": 1, "weights": [0.0]}},
        ):
            with self.assertRaisesRegex(ValueError, "non-timing"):
                compare_repeat({"a": old}, {"a": new | change})


class Derivatives(unittest.TestCase):
    def test_central_differences_including_linear_and_quadratic_regions(self):
        x = np.array([[2.0, 0.5], [-1.0, -3.0], [-2.0, 2.0]])
        actions = [0, 1, 1]
        target = np.array([0.01, 2.0, -2.0])
        flat = np.array(
            [0.3, -0.5, 0.2, 0.8, -0.1, 0.2, 0.4, -0.1, 0.7, 0.2, -0.2, 0.1]
        )
        model = layers(flat, 2, 2, 2)
        np.testing.assert_array_equal(pack(model), flat)

        def loss(theta):
            values = []
            w, b, v, c = layers(theta, 2, 2, 2)
            for row, a, y in zip(x, actions, target, strict=True):
                score = c[a]
                for k in range(2):
                    score += v[k, a] * max(0, b[k] + sum(row * w[:, k]))
                d = abs(score - y)
                values.append(d - 0.5 if d > 1 else 0.5 * d * d)
            return sum(values) / len(values)

        value, gradient_values = gradient(x, actions, target, model)
        self.assertAlmostEqual(value, loss(flat), places=14)
        step = 1e-5
        numeric = [
            (loss(flat + h) - loss(flat - h)) / (2 * step)
            for h in step * np.eye(len(flat))
        ]
        np.testing.assert_allclose(gradient_values, numeric, atol=5e-11, rtol=0.0)

    def test_kink_convention(self):
        weights = np.array([2.0, -2.0, 5.0, -1.0])
        value, grad = gradient(
            np.ones((1, 1)), [0], np.zeros(1), layers(weights, 1, 1, 1)
        )
        self.assertEqual(value, 0.5)
        np.testing.assert_array_equal(grad, [0.0, 0.0, 0.0, -1.0])


def example(method):
    sample = {
        "state": 0,
        "action": 0,
        "next": 1,
        "discount": 0.5,
        "reward": 0.0,
        "target": -1.0,
    }
    initial = {
        "weights": [0, -1, 0, 0, 0, 2, 4, 9],
        "problem": {
            "features": [[1], [2]],
            "live": [0, 1],
            "legal": [[0, 2], [0, 1]],
            "spec": {
                "method": method,
                "steps": 1,
                "batch": 1,
                "hidden": 1,
                "rate": 0.125,
                "sync": 2,
            },
            "samples": [sample],
        },
    }
    return initial


class Recurrences(unittest.TestCase):
    def test_illegal_max_mask_and_no_update(self):
        for method in ("double", "dqn"):
            initial = example(method)
            losses, values, actual, target = replay(initial)
            np.testing.assert_array_equal(losses, [0.0])
            np.testing.assert_array_equal(values, [[2, 9], [2, 4]])
            np.testing.assert_array_equal(actual, initial["weights"])
            np.testing.assert_array_equal(target, actual)

    def test_first_step_returns_and_target_sync(self):
        initial = example("returns")
        losses, values, actual, target = replay(initial)
        self.assertEqual(losses[0], 2.5)
        self.assertAlmostEqual(values[0][0], 2 - 0.125 / (1 + 1e-5), places=14)
        np.testing.assert_array_equal(target, initial["weights"])
        initial["problem"]["spec"]["sync"] = 1
        _, _, second, synced = replay(initial)
        np.testing.assert_array_equal(actual, second)
        np.testing.assert_array_equal(actual, synced)

    def test_terminal_does_not_bootstrap(self):
        initial = example("double")
        initial["problem"]["samples"][0].update(discount=0.0, next=None)
        self.assertEqual(replay(initial)[0][0], 1.5)
        initial["problem"]["samples"].clear()
        with self.assertRaises(ValueError):
            replay(initial)

    def test_risks_even_if_fewer_moves_disagree_overall(self):
        base = dict.fromkeys(
            (
                "mean",
                "start",
                "warm",
                "online",
                "loss",
                "target",
                "nominal_q",
                "nominal_online",
                "q_max",
                "q",
            ),
            0.0,
        )
        base.update(moves=[0, 1, 1], disagreements=[1, 2], excess={0: 0.01, 1: 0.002})
        candidate = dict(base, moves=[1, 0, 0], disagreements=[0], mean=-0.002)
        ratios, flags, changes = pair(base, candidate)
        self.assertEqual(set(flags), {"changed", "new_disagreement", "mean_drop"})
        self.assertEqual(changes, [0, 1, 2])
        self.assertEqual(ratios["q"], 1.0)
        base["q_max"] = 0.01
        candidate = dict(base, excess={1: 0.004, 2: 0.003}, q_max=0.004)
        self.assertEqual(set(pair(base, candidate)[1]), {"new_q", "worse_q"})
        for x, y in (([1], [float("nan")]), ([0], [0, 0]), ([], [])):
            with self.assertRaises(ValueError):
                differences(x, y)


if __name__ == "__main__":
    unittest.main()
