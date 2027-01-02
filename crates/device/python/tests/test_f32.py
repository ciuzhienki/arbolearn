"""Single-precision table conversion and search behavior."""

import os
import struct
import unittest
from importlib.util import find_spec

from arbolearn_native import F32Table, Table

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"


def simple_rows():
    return [
        {
            "player": 0,
            "value": [0.0],
            "legal": [True, True],
            "priors": [0.5, 0.5],
            "child": [1, 2],
            "reward": [[0.0], [0.0]],
            "discount": [1.0, 1.0],
        },
        {
            "player": 0,
            "value": [1.0],
            "legal": [False, False],
            "priors": [0.0, 0.0],
            "child": [0, 0],
            "reward": [[0.0], [0.0]],
            "discount": [0.0, 0.0],
        },
        {
            "player": 0,
            "value": [2.0],
            "legal": [False, False],
            "priors": [0.0, 0.0],
            "child": [0, 0],
            "reward": [[0.0], [0.0]],
            "discount": [0.0, 0.0],
        },
    ]


class F32TableTests(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None

    def test_calibrate_cached_predictions_at_readout(self):
        rows = simple_rows()
        rows[0]["priors"] = [1.04, 1.0]
        for child, q in enumerate((1.0, 1.01), start=1):
            rows[child] = dict(rows[0], value=[q])
        for kind in Table, F32Table:
            table = kind(rows, cuda=self.cuda)
            params = {"budget": 32, "row_budgets": [8, 32, 0], "max_depth": 1}
            roots = [0] * 3
            raw = table.search(roots, **params)
            capped = table.search(roots, root_scale_limit=4, **params)
            self.assertEqual(raw.action[:2], [0, 1])
            self.assertEqual(capped.action[:2], [0, 0])
            self.assertEqual(capped.visits, [[4, 4], [16, 16], [0, 0]])
            self.assertEqual(capped.visits, raw.visits)
            self.assertEqual(capped.qvalues, raw.qvalues)
            self.assertEqual(capped.value, raw.value)
            self.assertEqual(capped.improved[0], capped.improved[1])
            self.assertEqual(capped.policy_value[0], capped.policy_value[1])
            self.assertEqual(capped.improved[2], raw.improved[2])
            self.assertNotEqual(capped.improved[1], raw.improved[1])
            self.assertEqual(
                table.search(roots, root_scale_limit=4, actions_only=True, **params),
                capped.action,
            )
            for limit in (0, -1, 2**32, 1.5, False):
                with self.assertRaises((TypeError, ValueError)):
                    table.search([0], budget=8, root_scale_limit=limit)

    def test_rows_and_original_table_unchanged(self):
        base = Table(simple_rows(), workers=2)
        f32 = base.to_f32()
        self.assertIsInstance(f32, F32Table)

        opts = {"budget": 8, "seed": 3}
        double = base.search([0, 1, 2], **opts)
        single = f32.search([0, 1, 2], **opts)
        self.assertEqual(single.action, double.action)
        self.assertEqual(single.visits, double.visits)
        self.assertEqual(single.qvalues, double.qvalues)
        # The initial zero and eight visits give a root mean of 12 / 9.
        rounded = struct.unpack("f", struct.pack("f", 12 / 9))[0]
        self.assertEqual(single.value, [[rounded], [1.0], [2.0]])
        self.assertNotEqual(single.value, double.value)
        self.assertEqual(f32.search([0, 1, 2], actions_only=True, **opts), [1, -1, -1])

        # Dropping the original table must not affect the independent F32Table.
        expected = f32.search([0], **opts)
        del base
        self.assertEqual(f32.search([0], **opts), expected)

    def test_from_columns_and_multiple_workers(self):
        data = {
            "player": [0, 0, 0],
            "value": [[0.0], [1.0], [3.0]],
            "legal": [[True, True], [False, False], [False, False]],
            "priors": [[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]],
            "child": [[1, 2], [0, 0], [0, 0]],
            "reward": [[[0.0], [0.0]]] * 3,
            "discount": [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        }
        one = Table.from_columns(**data, workers=1).to_f32()
        four = Table.from_columns(**data, workers=4).to_f32()
        states = [0] * 16
        opts = {"budget": 12, "row_seeds": range(16)}
        self.assertEqual(four.search(states, **opts), one.search(states, **opts))
        self.assertEqual(
            F32Table.from_columns(**data, workers=4).search(states, **opts),
            one.search(states, **opts),
        )
        self.assertEqual(
            four.search(states, actions_only=True, **opts),
            one.search(states, actions_only=True, **opts),
        )

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_arrays_and_actions_only_arrays(self):
        import numpy as np

        f32 = Table(simple_rows(), workers=2).to_f32()
        result = f32.search([0, 1], budget=4, arrays=True)
        self.assertEqual(result.action.dtype, np.int64)
        self.assertEqual(result.visits.dtype, np.uint32)
        self.assertEqual(result.value.dtype, np.float64)
        self.assertEqual(result.qvalues.dtype, np.float64)
        np.testing.assert_array_equal(result.action, [1, -1])

        actions = f32.search([0, 1], budget=4, actions_only=True, arrays=True)
        self.assertEqual(actions.dtype, np.int64)
        np.testing.assert_array_equal(actions, [1, -1])

    def test_tiny_difference_ties_in_f32_and_changes_action(self):
        # 1e-12 is distinct in float64 but rounds to 1.0 in float32.
        rows = simple_rows()
        rows[1]["value"] = [1.0]
        rows[2]["value"] = [1.0 + 1e-12]
        f64_table = Table(rows, workers=1)
        f32_table = f64_table.to_f32()

        opts = {"budget": 2, "seed": 0, "gumbel_scale": 0.0, "candidates": 16}
        f64_result = f64_table.search([0], **opts)
        f32_result = f32_table.search([0], **opts)

        self.assertGreater(f64_result.qvalues[0][1][0], f64_result.qvalues[0][0][0])
        self.assertEqual(f64_result.action, [1])
        self.assertEqual(f32_result.qvalues[0][0][0], f32_result.qvalues[0][1][0])
        self.assertEqual(f32_result.action, [0])

        # Original float64 table remains unchanged after conversion.
        self.assertEqual(f64_table.search([0], **opts).action, [1])

    def test_out_of_range_conversion_rejected(self):
        rows = simple_rows()
        rows[1]["value"] = [1e300]
        table = Table(rows)
        with self.assertRaises(ValueError):
            table.to_f32()

    def test_relabeling_uses_the_single_precision_visited_scores(self):
        rows = simple_rows()
        rows[2]["value"] = [1.0 + 1e-12]
        table = Table(rows, cuda=self.cuda)
        single = table.to_f32()
        roots = single.search([0], budget=2, targets_for=0)
        # The trained rule sees a tie only in single precision.
        self.assertEqual(roots.targets().policy, [[0.5, 0.5]])
        self.assertEqual(roots.targets(use_visits=True).value, [1.0])
        self.assertEqual(
            table.search([0], budget=2, targets_for=0).targets().policy, [[0.0, 1.0]]
        )
        single.search([0], budget=19)
        self.assertEqual(roots.values(), [1.0])
        with self.assertRaises(ValueError):
            single.search([0], budget=2, targets_for=1)
        with self.assertRaises(ValueError):
            single.search([0], budget=0, targets_for=0)

    def test_direct_rows_use_the_same_normalization_and_precision(self):
        rows = simple_rows()
        rows[0]["priors"] = [1.7e308] * 2
        for compensated in (False, True):
            compact = F32Table(rows, cuda=self.cuda, compensated=compensated)
            staged = Table(rows, cuda=self.cuda).to_f32(compensated=compensated)
            for budget in (0, 1, 12, 57):
                self.assertEqual(
                    compact.search([0, 1, 2], budget=budget),
                    staged.search([0, 1, 2], budget=budget),
                )
        rows[0]["priors"] = [1e-80, 1.0]
        with self.assertRaisesRegex(ValueError, "state 0"):
            F32Table(rows)
        rows[0]["priors"] = [1.0, 0.0]
        rows[2]["value"] = [1e60]
        with self.assertRaisesRegex(ValueError, "state 2"):
            F32Table(rows)
        with self.assertRaises(ValueError):
            F32Table(rows, workers=0)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_direct_buffers_snapshot_strided_masked_and_stochastic_rows(self):
        import numpy as np

        rows = simple_rows()
        data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        data["chance"] = np.array([True, False, False])
        data["child"][1:] = -1
        data["priors"][1:] = np.nan
        data["priors"] = data["priors"].astype(">f8")
        data["reward"] = np.zeros((3, 4, 1), dtype=np.float32)[:, ::2]
        data["reward"][1:] = np.inf
        direct = F32Table.from_columns(**data, cuda=self.cuda, compensated=True)
        staged = Table.from_columns(**data, cuda=self.cuda).to_f32(compensated=True)
        data["value"][:] = 500
        data["legal"][:] = False
        self.assertEqual(
            direct.search([0, 2], budget=9), staged.search([0, 2], budget=9)
        )
        data["legal"][0] = True
        data["reward"][0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "state 0"):
            F32Table.from_columns(**data)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_single_column_bytes_are_used_only_when_inputs_fit(self):
        import numpy as np
        from arbolearn_native._table import _column_buffers

        rows = simple_rows()
        data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        for key in ("value", "reward", "discount", "priors"):
            data[key] = data[key].astype(">f4")
        data["reward"] = np.ones((3, 4, 1), dtype=np.float32)[:, ::2, :]
        data["priors"][0] = np.finfo(np.float32).max
        narrow, raw = _column_buffers(data, single=True)
        self.assertTrue(narrow)
        self.assertEqual(len(raw[4]), 4 * data["priors"].size)
        actual = F32Table.from_columns(**data, cuda=self.cuda)
        expected = Table.from_columns(**data, cuda=self.cuda).to_f32()
        data["reward"][:] = 7
        self.assertEqual(actual.search([0], budget=8), expected.search([0], budget=8))
        data["priors"] = data["priors"].astype(np.float64)
        data["priors"][0] = [1e-90, 1.0]
        narrow, raw = _column_buffers(data, single=True)
        self.assertFalse(narrow)
        self.assertEqual(len(raw[4]), 8 * data["priors"].size)
        with self.assertRaisesRegex(ValueError, "state 0"):
            F32Table.from_columns(**data)

    def test_frozen_support_and_decision_snapshots(self):
        rows = simple_rows()
        rows[1] = dict(rows[0], value=[0.5], child=[2, 2], reward=[[2.0], [-2.0]])
        source = Table(rows, cuda=self.cuda)
        opts = {"budget": 16, "retain_tree": True, "rule": "uct", "c": 5.0}
        wide = source.search([0, 1], **opts)
        for compensated in (False, True):
            table = source.to_f32(compensated=compensated)
            forest = table.search([0, 1], **opts)
            original = forest.result()
            self.assertLess(forest.tree_bytes, wide.tree_bytes)
            greedy = forest.decisions()
            improved = forest.improved_decisions()
            self.assertEqual(greedy.targets(), wide.targets())
            repeated = forest.revalue(epsilon=1.0).values()
            self.assertEqual(repeated, wide.revalue(epsilon=1.0).values())
            self.assertNotEqual(repeated[0], greedy.targets().value[0][0])
            self.assertEqual(forest.result(), original)
            del forest
            self.assertEqual(greedy.targets(), wide.targets())
            for p in improved.targets().policy:
                self.assertAlmostEqual(sum(p), 1.0, places=14)

    def test_frozen_thirds_and_no_visits(self):
        rows = simple_rows()
        for row in rows:
            for key in ("legal", "priors", "child", "reward", "discount"):
                row[key] = [*row[key], row[key][0]]
        table = F32Table(rows, cuda=self.cuda)
        for horizon in (None, 1):
            forest = table.search(
                [0, 0],
                budget=9,
                row_budgets=[0, 9],
                max_depth=horizon,
                retain_tree=True,
            )
            original = forest.result()
            self.assertNotEqual(sum(original.improved[0]), 1.0)
            labels = forest.improved_decisions().targets()
            self.assertEqual(labels.policy[0], [1 / 3] * 3)
            self.assertEqual(labels.value[0], [0.0])
            with self.assertRaises(ValueError):
                forest.revalue()
            self.assertEqual(forest.result(), original)

    def test_cpu_rejects_cuda_batch_limit(self):
        f32 = Table(simple_rows()).to_f32()
        forest = f32.search([0], budget=2, retain_tree=True)
        self.assertEqual(forest.result(), f32.search([0], budget=2))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            f32.search([0], budget=2, cuda_batch_limit=1)

    def test_cuda_batches_keep_the_single_precision_model(self):
        if self.cuda is None:
            self.skipTest("needs CUDA")
        rows = simple_rows()
        rows[2]["value"] = [1.0 + 1e-12]
        table = Table(rows, cuda=self.cuda)
        single = table.to_f32()
        self.assertEqual(table.search([0], budget=2).action, [1])
        del table
        roots = [0, 1, 0, 2, 0]
        opts = {"budget": 2, "row_budgets": [2, 0, 2, 0, 0]}
        expected = Table(rows).to_f32().search(roots, **opts)
        self.assertEqual(single.search(roots, **opts), expected)
        self.assertEqual(single.search(roots, cuda_batch_limit=2, **opts), expected)
        self.assertEqual(
            single.search(roots, actions_only=True, cuda_batch_limit=1, **opts),
            expected.action,
        )


if __name__ == "__main__":
    unittest.main()
