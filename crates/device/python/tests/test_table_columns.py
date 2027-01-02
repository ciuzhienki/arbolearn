"""A dense table and the row constructor agree on masks, payoffs, and prediction transforms."""

import os
import unittest
from unittest.mock import patch

from arbolearn_native import Table
from arbolearn_native._native import NativeTable
from arbolearn_native._table import _table_columns

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

try:
    import numpy as np
except ImportError:
    np = None


def inputs():
    nan = float("nan")
    return {
        "player": np.array([1, 0, 0], dtype=">i4"),
        "chance": np.array([0, 254, 0], dtype=np.uint8).view(np.bool_),
        "value": np.array([[2, 1], [4, 3], [6, 5]], dtype=">f8")[:, ::-1],
        "legal": np.array([[True, False, True], [True, True, False], [False] * 3]),
        "priors": np.asfortranarray([[0, nan, 0], [3, 1, nan], [nan] * 3]),
        "child": np.array([[1, -1, 2], [0, 2, -1], [-1] * 3]),
        "reward": np.array(
            [
                [[1, -1], [nan, nan], [3, 4]],
                [[-1, -2], [5, 6], [nan, nan]],
                [[nan, nan]] * 3,
            ],
            dtype=np.float32,
        ),
        "discount": np.broadcast_to(np.array(0.5), (3, 3)),
    }


def reference(data, **options):
    return Table.from_columns(**{k: x.tolist() for k, x in data.items()}, **options)


class ValueSnapshot(unittest.TestCase):
    def test_terminal_and_decision_values_change_without_mutating_the_old_table(self):
        data = {
            "player": [0, 0, 0],
            "value": [[0], [1], [2]],
            "legal": [[True, True], [False, False], [False, False]],
            "child": [[1, 2], [0, 0], [0, 0]],
            "priors": [[1, 1], [0, 0], [0, 0]],
            "reward": [[[0], [0]]] * 3,
            "discount": [[1, 1]] * 3,
        }
        base = Table.from_columns(**data, workers=2)
        only_left = [[1.0, 0.0], [0, 0], [0, 0]]
        actor = base.with_predictions(data["value"], only_left)
        self.assertEqual(actor.search([0], budget=1).visits, [[1, 0]])
        neg = float("-inf")
        logits = [[neg, 0.0], [0, 0], [0, 0]]
        actor = actor.with_predictions(data["value"], logits=logits)
        self.assertEqual(actor.search([0], budget=1).visits, [[0, 1]])
        with self.assertRaises(ValueError):
            base.with_predictions(data["value"])
        with self.assertRaises(ValueError):
            base.with_predictions(data["value"], only_left, logits=logits)
        for size in [0, 16, 47, 49, 56]:
            with self.assertRaises(ValueError):
                base._table.with_values(bytes(24), bytes(size))
        with self.assertRaises(ValueError):
            base._table.with_values(bytes(24), logits=True)
        saved = base.search([0], budget=10, retain_tree=True)
        updated = base.with_values([[9], [3], [-2]])
        self.assertEqual(updated.search([0], budget=10).action, [0])
        self.assertEqual(base.search([0], budget=10).action, [1])
        self.assertEqual(updated.search([0, 1, 2], budget=0).value, [[9], [3], [-2]])
        del base
        self.assertEqual(saved.result().action, [1])
        self.assertEqual(
            updated.with_values(data["value"]).search([0], budget=10), saved.result()
        )
        for bad in ([[1]] * 2, [[1, 2]] * 3, [[0], [1], [float("nan")]]):
            with self.assertRaises(ValueError):
                updated.with_values(bad)
        for size in [0, 16, 23, 25, 32]:
            with self.assertRaises(ValueError):
                updated._table.with_values(bytes(size))


@unittest.skipIf(np is None, "requires NumPy")
class TableColumns(unittest.TestCase):
    def setUp(self):
        self.cuda = 0 if TEST_CUDA else None

    def test_strided_inputs_and_frozen_transforms_match_rows(self):
        weights = {
            "inputs": 1,
            "hidden": 1,
            "outputs": 5,
            "data": [1, 0, 1, 0, 2, 3, -1, 1e6, -2, 1, 3, 1],
        }
        for transforms in (
            {},
            {
                "features": np.array([[1], [2], [3]]),
                "weights": weights,
                "lookahead": 0.75,
                "center_chance": True,
                "potential": [[-1, 0.25], [4, -6], [0, 0]],
            },
        ):
            data = inputs()
            options = dict(
                transforms, cuda=self.cuda, workers=1 if self.cuda is not None else 2
            )
            old = reference(data, **options)
            with patch(
                "arbolearn_native._node",
                side_effect=AssertionError("built a Python row"),
            ):
                new = Table.from_columns(**data, **options)
            for x in data.values():
                if x.flags.writeable:
                    x[...] = 0
            for budget in [0, 1, 32]:
                self.assertEqual(
                    new.search([0, 1, 2], budget=budget),
                    old.search([0, 1, 2], budget=budget),
                )

    def test_refresh_values_matches_a_rebuild_and_keeps_the_original_tree(self):
        data = inputs()
        base = Table.from_columns(**data, cuda=self.cuda)
        ids = [0, 1, 2, 0]
        before = base.search(ids, budget=12)
        saved = base.search(ids, budget=12, retain_tree=True)
        values = np.arange(12, dtype=">f4").reshape(3, 4)[:, ::-2]
        new = base.with_values(values)
        expected = reference(dict(data, value=values), cuda=self.cuda)
        values.fill(1000)
        self.assertEqual(base.search(ids, budget=12), before)
        del base
        for budget in [0, 1, 6, 24]:
            self.assertEqual(
                new.search(ids, budget=budget), expected.search(ids, budget=budget)
            )
        self.assertEqual(saved.result(), before)
        self.assertEqual(new.with_values(data["value"]).search(ids, budget=12), before)

    def test_actor_updates_preserve_chance_probabilities_masks_and_older_trees(self):
        data = inputs()
        base = Table.from_columns(**data, cuda=self.cuda)
        ids = [0, 1, 2, 0]
        before = base.search(ids, budget=12)
        saved = base.search(ids, budget=12, retain_tree=True)
        values = np.arange(12, dtype=">f4").reshape(3, 4)[:, ::-2]
        options = {"cuda": self.cuda}
        for pair, weights in (
            ((-np.inf, -np.inf), [0, 0]),
            ((-np.inf, 0), [0, 1]),
            ((2, -np.inf), [1, 0]),
            ((8000, 8000), [1, 1]),
        ):
            logits = np.full((3, 6), np.nan, dtype=">f4")[:, ::-2]
            logits[0] = pair[0], np.inf, pair[1]
            priors = np.full((3, 3), np.nan, order="F")
            priors[0, [0, 2]] = weights
            actor = base.with_predictions(values, priors)
            network = actor.with_predictions(values, logits=logits)
            raw = data["priors"].copy()
            raw[0] = priors[0]
            expected = reference(dict(data, value=values, priors=raw), **options)
            logits.fill(0)
            priors.fill(-1)
            for budget in (0, 1, 32):
                reference_result = expected.search(ids, budget=budget)
                for updated in (actor, network):
                    self.assertEqual(
                        updated.search(ids, budget=budget), reference_result
                    )
        self.assertEqual(base.search(ids, budget=12), before)
        self.assertEqual(saved.result(), before)

    def test_bad_actor_columns_do_not_change_successful_snapshots(self):
        data = inputs()
        base = Table.from_columns(**data, cuda=self.cuda)
        p = data["priors"].copy()
        v = data["value"]
        before = base.search([0], budget=12)
        for bad in [p[:-1], p.ravel(), p[:, :-1]]:
            with self.assertRaises(ValueError):
                base.with_predictions(v, bad)
        for dtype in [complex, bool, str]:
            with self.assertRaises(TypeError):
                base.with_predictions(v, logits=p.astype(dtype))
        for x in [np.inf, np.nan, -1]:
            p[0, 2] = x
            with self.assertRaises(ValueError):
                base.with_predictions(v, p)
            if x != -1:
                with self.assertRaises(ValueError):
                    base.with_predictions(v, logits=p)
        self.assertEqual(base.search([0], budget=12), before)

    def test_refresh_rejects_transposes_nonfinite_and_complex_values(self):
        data = inputs()
        base = Table.from_columns(**data, cuda=self.cuda)
        v = data["value"]
        for bad in [v.T, v.ravel(), v[:, 0], v[:-1]]:
            with self.assertRaises(ValueError):
                base.with_values(bad)
        for kind in [complex, bool, str]:
            with self.assertRaises(TypeError):
                base.with_values(v.astype(kind))
        v[-1, -1] = np.inf
        with self.assertRaises(ValueError):
            base.with_values(v)

    def test_signed_padding_survives_narrow_and_non_native_columns(self):
        data = inputs()
        expected = reference(data).search([0], budget=8)
        for dtype in (np.int8, ">i2", np.int32, ">i4"):
            child = data["child"].astype(dtype)
            child[0, 1] = np.iinfo(dtype).min
            table = Table.from_columns(**dict(data, child=child))
            self.assertEqual(table.search([0], budget=8), expected)
            child[0, 0] = np.iinfo(dtype).min
            with self.assertRaises(ValueError):
                Table.from_columns(**dict(data, child=child))

    def test_unaligned_numbers_and_unsigned_padding(self):
        data = inputs()
        del data["chance"]
        x = data["reward"]
        buffer = bytearray(x.nbytes + 1)
        view = np.ndarray(x.shape, dtype=x.dtype, buffer=buffer, offset=1)
        view[...] = x
        view.flags.writeable = False
        data["reward"] = view
        data["child"] = data["child"].astype(np.uint64)
        model = Table.from_columns(**data, cuda=self.cuda)
        old = reference(data, cuda=self.cuda)
        self.assertEqual(model.search([0], budget=21), old.search([0], budget=21))
        data["child"][0, 0] = 2**32 + 1
        with self.assertRaises(ValueError):
            Table.from_columns(**data)

    def test_shape_and_type_checks_precede_packing(self):
        data = inputs()
        for name, value in data.items():
            with self.subTest(field=name), self.assertRaises(ValueError):
                Table.from_columns(**dict(data, **{name: value[:-1]}))
        for name in ["priors", "child", "legal", "reward", "discount"]:
            with self.subTest(field=name), self.assertRaises(ValueError):
                Table.from_columns(**dict(data, **{name: data[name][:, :1]}))
        for name, kind in [
            ("chance", np.uint8),
            ("legal", np.uint8),
            ("player", bool),
            ("child", float),
            ("value", complex),
        ]:
            with self.subTest(field=name), self.assertRaises(TypeError):
                Table.from_columns(**dict(data, **{name: data[name].astype(kind)}))
        bad = data["child"].copy()
        bad[1, 0] = -1
        with self.assertRaises(ValueError):
            Table.from_columns(**dict(data, child=bad))
        with self.assertRaises(ValueError):
            Table.from_columns(**data, weights={})
        with self.assertRaises(ValueError):
            Table.from_columns(**data, workers=0)
        with self.assertRaises(ValueError):
            Table.from_columns(**data, potential=[[1, 1]] * 3)

    def test_native_entry_checks_all_lengths(self):
        raw = _table_columns(inputs())
        for i, x in enumerate(raw):
            with self.subTest(field=i), self.assertRaises(ValueError):
                NativeTable.from_columns((*raw[:i], x[:-1], *raw[i + 1 :]), 1, None)

    def test_custom_constructors_and_object_columns_keep_the_row_path(self):
        class Custom(Table):
            def __init__(self, rows, **options):
                self.called = True
                super().__init__(rows, **options)

        class Values(np.ndarray):
            def tolist(self):
                return [[0.0, 0.0]] * len(self)

        data = inputs()
        self.assertTrue(Custom.from_columns(**data).called)
        data["value"] = data["value"].view(Values)
        self.assertEqual(
            Table.from_columns(**data).search([2], budget=0).value, [[0.0, 0.0]]
        )
        data = inputs()
        data["child"] = data["child"].astype(object)
        data["child"][0, 1] = None
        self.assertEqual(
            Table.from_columns(**data).search([0], budget=12),
            reference(data).search([0], budget=12),
        )
