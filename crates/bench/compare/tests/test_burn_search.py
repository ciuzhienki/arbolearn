"""Test the NumPy path of burn_search on real openings and hand-written results."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import burn_search
import numpy as np

# The opening for black, then the reply to d3 for white. Squares are row * 8 + column.
MOVES = ([], [19])
OWN = ((28, 35), (36,))
OPPONENT = ((27, 36), (19, 27, 28, 35))
SCORES = ({19: 1, 26: 0, 37: -1, 44: 0}, {18: -1, 20: 0, 34: 1})
# One board improves and one gets worse at 32. The second board improves again at 128.
CHOICES = {8: (26, 20), 32: (19, 18), 128: (19, 34)}


def position(i):
    features = np.zeros((64, 2), int)
    features[OWN[i], 0] = features[OPPONENT[i], 1] = 1
    return {
        "moves": list(MOVES[i]),
        "values": [list(pair) for pair in SCORES[i].items()],
        "features": features.ravel().tolist(),
    }


def search(budget, mode):
    row = {"budget": budget, "mode": mode, "actions": list(CHOICES[budget])}
    row |= {"ms": [2.0, 1.0], "inference": [1.0, 0.5]}
    row |= {"calls": 4, "rows": 8, "changes": 1}
    if mode in burn_search.MATCHED:
        policies = [[19, 0.75], [26, 0.25]], [[18, 0.5], [34, 0.5]]
        row["targets"] = [{"policy": p, "value": 0.25} for p in policies]
    return row


def implementation(name):
    # Zero weights give a uniform legal prior and a value of zero.
    priors = [[1 / len(scores)] * len(scores) for scores in SCORES]
    rows = [search(b, m) for b in burn_search.BUDGETS for m in burn_search.MODES]
    predictions = [{"priors": p, "value": 0.0} for p in priors]
    return {"name": name, "predictions": predictions, "search": rows}


def document():
    return {
        "width": 1,
        "blocks": 0,
        "weights": [0.0] * (2 * 9 + 64 * 66),
        "positions": [position(0), position(1)],
        "implementations": [implementation("First"), implementation("Second")],
    }


def find(data, engine, mode, budget=128):
    rows = data["implementations"][engine]["search"]
    return next(r for r in rows if (r["mode"], r["budget"]) == (mode, budget))


class BurnSearchTest(unittest.TestCase):
    def setUp(self):
        # A None entry makes every import of JAX fail.
        patcher = mock.patch.dict(sys.modules, {"jax": None})
        patcher.start()
        self.addCleanup(patcher.stop)

    def compare(self, data, strict=True):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            burn_search.compare_numpy(data, strict)
        return out.getvalue()

    def test_accepts_all_variants(self):
        text = self.compare(document())
        self.assertEqual(text.count("first/median 2.0000/1.0000 ms"), 3 * 6 * 2)
        self.assertEqual(text.count("better 1, worse 1, same 0"), 6 * 2)
        self.assertEqual(text.count("better 1, worse 0, same 1"), 6 * 2)
        self.assertEqual(text.count("0 actions differ from First"), 3 * 3)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "search.json"
            path.write_text(json.dumps(document()))
            argv = ["burn_search.py", str(path), "--backend", "numpy", "--strict"]
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                burn_search.main()
        self.assertIn("Budget 128", out.getvalue())

    def test_strict_rejects_differences(self):
        targets = search(128, "Pgx")["targets"]
        policy = [{**targets[0], "policy": [[19, 0.7], [26, 0.3]]}, targets[1]]
        value = [{**targets[0], "value": 0.5}, targets[1]]
        cases = (
            ("Graph", {"actions": [26, 34]}, "regret 0.500000"),
            ("Pgx", {"actions": [26, 34]}, "1 actions differ from First"),
            ("Gumbel", {"targets": policy}, "error 0.05/0, 1 rows above"),
            ("Reconsider", {"targets": value}, "error 0/0.25, 1 rows above"),
        )
        for mode, change, message in cases:
            with self.subTest(mode=mode):
                data = document()
                find(data, 1, mode).update(change)
                self.assertIn(message, self.compare(data, strict=False))
                with self.assertRaises(AssertionError):
                    self.compare(data)

    def test_rejects_invalid_records(self):
        def root(data):
            return data["positions"][0]

        def prediction(data):
            return data["implementations"][1]["predictions"][0]

        def row(data):
            return find(data, 1, "Graph")

        def first(data):
            return find(data, 0, "Pgx")["targets"][0]

        def second(data):
            return find(data, 1, "Pgx")["targets"][0]

        # Array mismatches raise AssertionError without a message to check here.
        slot, value = "invalid policy slot", "invalid training values"
        cases = (
            (root, {"moves": [0]}, "illegal move at ply 0"),
            (root, {"moves": [19]}, "wrong legal moves at position 0"),
            (root, {"features": position(1)["features"]}, None),
            (prediction, {"priors": [0.5, 0.5]}, "incomplete Rust predictions"),
            (prediction, {"priors": [0.3, 0.2, 0.25, 0.25]}, None),
            (prediction, {"value": math.nan}, None),
            (row, {"actions": [18, 34]}, "illegal move"),
            (row, {"actions": [65, 34]}, "invalid action slots"),
            (row, {"ms": [math.inf, 1.0]}, "invalid times"),
            (row, {"ms": [1.0, math.inf]}, "invalid times"),
            (row, {"inference": [math.nan, 0.5]}, "invalid evaluator times"),
            (row, {"inference": [1.0]}, "invalid evaluator times"),
            (row, {"inference": [0.1, 1.1]}, "invalid evaluator times"),
            (row, {"inference": [1.0, -0.4]}, "invalid evaluator times"),
            (row, {"rows": 3}, "invalid evaluator counts"),
            (row, {"changes": 4}, "invalid evaluator counts"),
            (row, {"calls": True}, "invalid evaluator counts"),
            (row, {"mode": "Tree"}, "missing or duplicate Rust variant"),
            (first, {"policy": [[18, 1.0]]}, slot),
            (second, {"policy": [[19, 0.5], [19, 0.5]]}, slot),
            (second, {"policy": [[19, 1.5], [26, -0.5]]}, slot),
            (second, {"policy": [[19, 0.9]]}, None),
            (second, {"value": math.inf}, value),
        )
        for locate, change, message in cases:
            with self.subTest(record=locate.__name__, change=change):
                data = document()
                locate(data).update(change)
                error = ValueError if message else AssertionError
                with self.assertRaisesRegex(error, message or ""):
                    self.compare(data, strict=False)

    def test_rejects_missing_and_repeated_variants(self):
        for change in (
            list.pop,
            lambda rows: rows.append(rows[-1]),
            lambda rows: rows.append({**rows[-1], "budget": 31}),
        ):
            data = document()
            change(data["implementations"][1]["search"])
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                self.compare(data)


if __name__ == "__main__":
    unittest.main()
