"""Small synthetic checks for the independent verifier. No experiment files required."""

import sys
import unittest
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural import oracle as check


def predictor(weights):
    params = [0.0] * check.PARAMETERS
    for i, value in weights.items():
        params[i] = value
    return check.Model(pack(f"<{len(params)}f", *params))


class Predictor(unittest.TestCase):
    def test_cancellation_requires_a_fused_hidden_update(self):
        x = 1 + 2**-7
        model = predictor({0: 1 + 2**-23, 12288: -x - 2**-23, 12416: 1})
        self.assertEqual(model([x] + [0] * 95), 2**-30)

    def test_round_after_each_hidden_update(self):
        # The exact midpoint rounds to 1.0 before cancellation.
        model = predictor({0: 2**-24, 128: -1, 12288: 1, 12416: 1})
        self.assertEqual(model([1, 1] + [0] * 94), 0)
        with self.assertRaisesRegex(ValueError, "feature range"):
            model([2**-8] + [0] * 95)

    def test_reject_out_of_range_parameters(self):
        for weight in (float("nan"), 2**-40, 16):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                predictor({1: weight})

    def test_torus_and_cutoff(self):
        board = SimpleNamespace(
            tiles=[0] * 224 + [15] * 32,
            row=lambda _: ([(i, None) for i in range(32)], None, None),
        )
        x = check.features(board, (6, 0, 31))
        self.assertEqual([x[j] * 16 for j in (0, 1, 7, 8, 9)], [31, 24, 30, 7, 0])
        self.assertEqual(x[32:64], [15 / 16] * 32)
        self.assertEqual(x[64:72], [i / 8 for i in range(31, 23, -1)])
        self.assertEqual(x[72:80], [1, 1] + [0] * 6)
        self.assertEqual(x[80:88], [-1.875, 1.875] + [0] * 6)
        self.assertEqual(x[88:], [-1, 3] + [0] * 6)
        last = check.features(board, (7, 31, 0))
        self.assertEqual(last[32:64], [0] * 32)
        self.assertEqual(last[72:80], [1] + [0] * 7)


class Clocks(unittest.TestCase):
    def test_upload_is_per_cell_and_load_is_per_process(self):
        rows = {"a": {"startup": [[8, 100]]}, "b": {"startup": [[8, 90]]}}
        self.assertEqual(check.startup(rows, False), (8, {"a": 100, "b": 90}))
        rows["b"]["startup"][0][0] = 9
        with self.assertRaisesRegex(ValueError, "process-wide"):
            check.startup(rows, False)
        del rows["b"]["startup"]
        with self.assertRaisesRegex(ValueError, "startup count"):
            check.startup(rows, True)
        del rows["a"]["startup"]
        self.assertEqual(check.startup(rows, True), (None, {}))
        with self.assertRaisesRegex(ValueError, "startup count"):
            check.startup(rows, False)

    def test_warmup_and_reverse_order(self):
        rows = []
        for group in range(2):
            for turn in range(2):
                for pos in range(16):
                    method = 15 - pos if turn else pos
                    rows.append([group, turn, pos, method, 1 + 100 * group + method])
        cell = SimpleNamespace(key="test", budget=32, lanes=64)
        with patch.object(check.ref, "index", side_effect=lambda _, n: n - 1):
            self.assertEqual(
                check.paired_clocks(cell, rows, 0, 1, True),
                [[202 + 2 * i for i in range(16)]],
            )
            with patch.object(check.ref, "words") as rng:
                check.paired_clocks(cell, rows, 6, 1, True)
                rng.assert_called_once_with(
                    0xE834B2EE00000006 + (32 << 44) + (64 << 32)
                )
            rows[16][3] = 0
            with self.assertRaisesRegex(ValueError, "clock"):
                check.paired_clocks(cell, rows, 0, 1, True)

    def test_strict_upper_endpoint_and_both_controls(self):
        def panel(k):
            return SimpleNamespace(
                pairs=[[100, 0, x] for x in [89] * (16 - k) + [90] * k],
                gpu=[[1], [], [1]],
                flips=[0, 0, 0],
            )

        a, b = panel(3), panel(3)
        self.assertEqual(check.comparison([a, b], 2, 0)[-1], 1)
        self.assertEqual(check.comparison([a, panel(4)], 2, 0)[-1], 0)
        a.flips[0] = 1
        self.assertEqual(check.comparison([a, b], 2, 0)[-1], 0)
        a.flips[0] = 0
        b.gpu[2] = [2]
        self.assertEqual(check.comparison([a, b], 2, 0)[-1], 0)

    def test_tied_returns_still_count_as_different_actions(self):
        panel = SimpleNamespace(
            q=[[7, 7, 3], [0, 4, 0]],
            host=[[0, 1]] * len(check.HOST),
            gpu=[[1, 0]] + [[0, 1]] * 13,
        )
        result = check.quality([panel], len(check.HOST))
        self.assertEqual(result[:6], (2, 1, 7, 4, 1, 4))
        self.assertEqual(result[10:12], (2, 4))


if __name__ == "__main__":
    unittest.main()
