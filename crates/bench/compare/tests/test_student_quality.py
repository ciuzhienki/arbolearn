"""Check paired direct policy quality on solved Othello roots."""

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

COMPARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPARE / "training"))
sys.path.insert(0, str(COMPARE / "python"))
sys.path.insert(0, str(COMPARE / "python" / "othello_fit"))

import quality_student as quality


class StudentQualityTest(unittest.TestCase):
    def test_score_ties_and_regret_keep_the_same_denominator(self):
        scores = [{1: 1, 2: -1}, {1: 0, 2: 0, 3: -1}, {1: 1, 3: 0}, {1: 0, 2: -1}]
        left = [(1, 0.75), (1, 0.25), (3, 0.5), (1, -0.5)]
        right = [(2, 1.0), (2, 0.0), (1, 1.0), (1, 0.0)]
        record = {"width": 1, "blocks": 0}
        arms = {"rust": {"first": right, "final": left}, "jax": right, "copy": left}
        with (
            patch.object(quality, "_panel", return_value=(scores, None, None)) as panel,
            patch.object(quality, "_predict", side_effect=lambda _, w, *rest: w),
        ):
            result = quality.evaluate(record, arms)
        panel.assert_called_once_with(record)
        self.assertEqual(result["holdout"], 4)
        first, same, reverse = result["pairs"]
        self.assertEqual(
            first,
            {
                "left": "rust",
                "right": "jax",
                "disagreements": 3,
                "disagreement_rate": 0.75,
                "left_better": 1,
                "right_better": 1,
                "equal_score_disagreements": 1,
            },
        )
        self.assertEqual(same["disagreements"], 0)
        self.assertEqual(reverse["disagreements"], 3)
        rust, jax = (result["arms"][name] for name in ("rust", "jax"))
        self.assertEqual(rust["optimal"], 3)
        self.assertEqual(rust["regret"], 1)
        self.assertEqual(rust["mean_regret"], 0.25)
        self.assertEqual(rust["value_mae"], 0.375)
        self.assertAlmostEqual(rust["value_rmse"], math.sqrt(0.625 / 4))
        self.assertEqual(rust["value_max_abs"], 0.5)
        self.assertEqual(jax["optimal_rate"], 0.75)
        self.assertEqual(jax["regret"], 2)
        # The value target is the optimal score, even on a wrong move.
        self.assertEqual(jax["value_rmse"], 0)
        json.dumps(result, allow_nan=False)

    def test_invalid_choices_values_or_lengths_fail(self):
        for rows in [
            [],
            [(2, 0), (2, 1)],
            [(True, 0)],
            [(0, 0)],
            [(1, False)],
            [(1, math.nan)],
            [(1, -1.1)],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                quality._grade([{1: 0, 2: 1}], rows)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class StudentQualityNumpyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from othello_training import test_training

        cls.corpus = test_training

    def test_original_holdout_and_legal_mask_use_the_final_coefficients(self):
        data = self.corpus.document()
        bad = self.corpus.weights(self.corpus.LOGIT, extra=37)
        bad[18 + 35 * 65] = 100  # Illegal slot zero outranks all legal moves.
        arms = {"a": data["final"], "b": {"first": data["final"], "final": bad}}
        with patch.dict(sys.modules, {"jax": None, "pgx": None}):
            result = quality.evaluate(data, arms)
        self.assertEqual(result["holdout"], 1)
        self.assertEqual(result["arms"]["a"]["optimal"], 1)
        self.assertEqual(result["arms"]["b"]["mean_regret"], 2)
        self.assertAlmostEqual(result["arms"]["b"]["value_mae"], 0.5)
        self.assertEqual(result["pairs"][0]["left_better"], 1)
        self.assertEqual(result["pairs"][0]["disagreement_rate"], 1)

    def test_board_replay_rejects_features_and_cross_split_leaks(self):
        data = self.corpus.document()
        bad = self.corpus.document()
        bad["features"][-1][0] = 1
        extra = data | {"source": "separate", "value_positions": data["positions"][:2]}
        for invalid in [bad, self.corpus.symmetric_leak(), extra]:
            with self.assertRaises(ValueError):
                quality.evaluate(invalid, {"a": data["final"]})

    def test_missing_or_malformed_weights_fail(self):
        data = self.corpus.document()
        for arm in [
            {"first": data["first"]},
            {"width": 2, "final": data["final"]},
            [],
            [math.inf] * len(data["final"]),
        ]:
            with self.assertRaises(ValueError):
                quality.evaluate(data, {"a": arm})


if __name__ == "__main__":
    unittest.main()
