"""Prediction updates on single-precision tables match converting an updated table."""

import os
import struct
import unittest
from importlib.util import find_spec

from arbolearn_native import F32Table, Table

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

NAN, INF = float("nan"), float("inf")
VALUES = [[0.1, -0.1], [0.2, 0.7], [1.3, -0.6], [-0.4, 0.9]]


def rounded(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def head(left, right):
    """Fill every slot that an update must ignore with NaN."""
    return [[left, NAN, right]] + [[NAN] * 3 for _ in range(3)]


def rows():
    """A decision leads to a chance state or a terminal. The middle move is illegal."""
    terminal = {
        "player": 0,
        "value": [0.0, 0.0],
        "legal": [False] * 3,
        "priors": [0.0] * 3,
        "child": [0] * 3,
        "reward": [[0.0, 0.0]] * 3,
        "discount": [0.0] * 3,
    }
    decision = dict(
        terminal,
        legal=[True, False, True],
        priors=[0.6, 0.0, 0.4],
        child=[1, 0, 2],
        reward=[[0.1, -0.1], [0.0, 0.0], [0.3, 0.2]],
        discount=[0.9, 0.0, 0.7],
    )
    chance = dict(
        terminal,
        chance=True,
        legal=[True, True, False],
        priors=[0.3, 0.7, 0.0],
        child=[2, 3, 0],
        discount=[1.0, 1.0, 0.0],
    )
    return [decision, chance, terminal, dict(terminal)]


def takeaway():
    """Take one or two of up to 15 stones. All initial predictions are zero."""
    return [
        {
            "player": player,
            "value": [0.0, 0.0],
            "legal": [stones >= take for take in (1, 2)],
            "priors": [1.0, 1.0],
            "child": [2 * max(stones - take, 0) + 1 - player for take in (1, 2)],
            "reward": [[0.0, 0.0]] * 2,
            "discount": [1.0, 1.0],
        }
        for stones in range(16)
        for player in range(2)
    ]


class F32UpdateTests(unittest.TestCase):
    def setUp(self):
        cuda = TEST_CUDA
        self.options = {"cuda": 0} if cuda else {"workers": 3}

    def assert_same_search(self, actual, expected):
        self.assertIsInstance(actual, F32Table)
        for budget in (0, 1, 24):
            opts = {"budget": budget, "seed": 5, "gumbel_scale": 0.5}
            ids = [0, 1, 2, 3, 0]
            self.assertEqual(actual.search(ids, **opts), expected.search(ids, **opts))

    def test_updates_match_converting_the_updated_double_table(self):
        base = Table(rows(), **self.options)
        for compensated in (False, True):
            single = base.to_f32(compensated=compensated)
            before = single.search([0, 1], budget=24)
            self.assert_same_search(
                single.with_values(VALUES),
                base.with_values(VALUES).to_f32(compensated=compensated),
            )
            for update in (
                {"priors": head(0.1, 0.3)},
                {"priors": head(0.0, 0.0)},
                {"priors": head(0.0, 2.0)},
                {"logits": head(0.3, -1.7)},
                {"logits": head(8000.0, 8000.0)},
                {"logits": head(-INF, 0.0)},
                {"logits": head(-INF, -INF)},
            ):
                with self.subTest(update=update, compensated=compensated):
                    double = base.with_predictions(VALUES, **update)
                    actor = single.with_predictions(VALUES, **update)
                    self.assert_same_search(
                        actor, double.to_f32(compensated=compensated)
                    )
                    # A later critic update must keep the new policy.
                    zeros = [[0.0, 0.0]] * 4
                    self.assert_same_search(
                        actor.with_values(zeros),
                        double.with_values(zeros).to_f32(compensated=compensated),
                    )
            self.assertEqual(single.search([0, 1], budget=24), before)

    def test_update_rounds_values_and_outlives_older_snapshots(self):
        base = Table(rows(), **self.options)
        single = base.to_f32()
        updated = single.with_values(VALUES)
        del base, single
        self.assertEqual(
            updated.search([0, 1, 2, 3], budget=0).value,
            [[rounded(x) for x in row] for row in VALUES],
        )

    def test_updates_keep_compensated_backups(self):
        # After 31 visits each, both moves have the same exact mean of 1 / 31.
        # Only uncompensated float32 updates separate them.
        base = Table(takeaway(), **self.options)
        values = [[-1.0, 1.0], [1.0, -1.0]] + [[0.0, 0.0]] * 30
        priors = [[1.0, 1.0]] * 32
        results = []
        for compensated in (False, True):
            single = base.to_f32(compensated=compensated)
            double = base.with_values(values)
            expected = double.to_f32(compensated=compensated).search([18], budget=62)
            for updated in (
                single.with_values(values),
                single.with_predictions(values, priors),
                single.with_predictions(values, logits=priors),
            ):
                self.assertEqual(updated.search([18], budget=62), expected)
            results.append(expected)
        self.assertNotEqual(results[0].qvalues, results[1].qvalues)

    def test_overflow_and_lost_support_leave_the_table_usable(self):
        base = Table(rows(), **self.options)
        single = base.to_f32()
        before = single.search([0], budget=12)
        for bad in (1e39, -1e39):
            values = [*VALUES[:3], [0.0, bad]]
            base.with_values(values)
            with self.assertRaises(ValueError):
                single.with_values(values)
            with self.assertRaises(ValueError):
                single.with_predictions(values, head(1.0, 1.0))
        for update in ({"priors": head(1e-60, 1.0)}, {"logits": head(-200.0, 0.0)}):
            base.with_predictions(VALUES, **update)
            with self.assertRaises(ValueError):
                single.with_predictions(VALUES, **update)
        # Normalization in float64 precedes rounding, so a common scale is harmless.
        self.assert_same_search(
            single.with_predictions(VALUES, head(1e-60, 3e-60)),
            base.with_predictions(VALUES, head(1e-60, 3e-60)).to_f32(),
        )
        # Values carry no support, so a tiny one can round to zero.
        tiny = single.with_values([[1e-60, -1e-60], *VALUES[1:]])
        self.assertEqual(tiny.search([0], budget=0).value, [[0.0, 0.0]])
        self.assertEqual(single.search([0], budget=12), before)

    def test_updates_share_input_checks_with_the_double_table(self):
        base = Table(rows(), **self.options)
        good = head(1.0, 1.0)
        for table in (base, base.to_f32()):
            for bad in (VALUES[:3], [[0.0]] * 4, [*VALUES[:3], [0.0, NAN]]):
                with self.assertRaises(ValueError):
                    table.with_values(bad)
                with self.assertRaises(ValueError):
                    table.with_predictions(bad, good)
            for args in ({}, {"priors": good, "logits": good}):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    table.with_predictions(VALUES, **args)
            for bad in (good[:3], [[1.0]] * 4, head(-1.0, 1.0), head(INF, 1.0)):
                with self.assertRaises(ValueError):
                    table.with_predictions(VALUES, bad)
            for x in (NAN, INF):
                with self.assertRaises(ValueError):
                    table.with_predictions(VALUES, logits=head(x, 0.0))

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_array_inputs_match_lists_and_are_not_retained(self):
        import numpy as np

        single = Table(rows(), **self.options).to_f32()
        values = np.array(VALUES, dtype=">f8")[:, ::-1]
        priors = np.asfortranarray(head(0.1, 0.3))
        updated = single.with_predictions(values, priors)
        expected = single.with_predictions(values.tolist(), priors.tolist())
        values[...] = priors[...] = 0
        self.assert_same_search(updated, expected)
        for kind in (complex, bool, str):
            with self.assertRaises(TypeError):
                single.with_values(values.astype(kind))
            with self.assertRaises(TypeError):
                single.with_predictions(values, logits=priors.astype(kind))

    def test_cuda_updates_stay_on_the_device(self):
        if "cuda" not in self.options:
            self.skipTest("needs CUDA")
        base = Table(rows(), **self.options)
        single = base.to_f32()
        updated = [
            single.with_values(VALUES),
            single.with_predictions(VALUES, head(0.1, 0.3)),
            single.with_predictions(VALUES, logits=head(0.3, -1.7)),
        ]
        del base, single
        roots = [0, 1, 0, 2, 0]
        for table in updated:
            # Only a CUDA model accepts this limit.
            whole = table.search(roots, budget=12)
            self.assertEqual(table.search(roots, budget=12, cuda_batch_limit=2), whole)
            self.assertEqual(
                table.search(roots, budget=12, actions_only=True, cuda_batch_limit=1),
                whole.action,
            )
            forest = table.search(roots, budget=12, retain_tree=True)
            self.assertEqual(forest.result(), whole)
            batch = table.search([0], budget=12, targets_for=0)
            targets = batch.targets(use_visits=True)
            counts = whole.visits[0]
            policy = [n / sum(counts) for n in counts]
            self.assertEqual(targets.policy, [policy])
            expected = sum(
                p * q[0] for p, q in zip(policy, whole.qvalues[0], strict=True)
            )
            self.assertAlmostEqual(targets.value[0], expected)
            with self.assertRaises(ValueError):
                table.search([0], budget=12, targets_for=2)


if __name__ == "__main__":
    unittest.main()
