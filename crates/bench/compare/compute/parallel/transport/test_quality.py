"""Synthetic transport records test the scorekeeper after board verification."""

import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from . import quality
else:
    import quality

import review


def fixture():
    labels = [
        {1: 1, 2: 1, 3: -1} if i < 64 else {1: -1, 2: -1, 3: -1} for i in range(128)
    ]
    rows = {}
    for n, b, mode in product((1, 32), (32, 128), quality.MODES):
        for start in range(0, 128, 4 if n == 1 else 32):
            rows[n, b, mode, start] = {
                "n": n,
                "budget": b,
                "start": start,
                "mode": mode,
                "audit": True,
                "action": [1] * n,
                "visits": ([0, b // 2, b // 4, b // 4] + [0] * 61) * n,
                "improved": ([0.0, 0.25, 0.5, 0.25] + [0.0] * 61) * n,
                "value": [0.0] * (n * 2),
                "policy_value": [0.0] * (n * 2),
                "qvalues": [0.0] * (n * 130),
                "trace": [
                    [[v, a, 1, 16, 0, v == 1] for _ in range(n)]
                    for a, v in enumerate((0, 1, 3), 1)
                ]
                + [[None] * n for _ in range(b - 3)],
                "logical": 4 * n,
                "terminal": n,
                "padding": (b - 3) * n,
                "waves": b + 1,
                "physical": (b + 1) * n,
            }
    return rows, labels


def pick(rows, **cell):
    (found,) = [row for row in rows if all(row[k] == v for k, v in cell.items())]
    return found


def change(row, lane, move):
    row["action"][lane] = move
    idx = 65 * lane
    counts = row["visits"]
    counts[idx + 1], counts[idx + move] = counts[idx + move], counts[idx + 1]


class TestQuality(unittest.TestCase):
    def test_separate_denominators_and_replay_cost(self):
        expected, labels = fixture()
        self.assertEqual(len(expected), 432)
        tables = quality.tables(expected, labels)
        self.assertEqual(len(tables["quality"]), 48)
        self.assertEqual(len(tables["agreement"]), 88)
        for rows in tables.values():
            self.assertEqual(len(review.tsv(rows).splitlines()), len(rows) + 1)
        for r in tables["quality"]:
            n, b = r["n"], r["budget"]
            count = 16 if n == 1 else 64
            tied_wins = r["empty"] == 4
            self.assertEqual(r["roots"], count)
            self.assertEqual(r["requests"], count // n)
            self.assertEqual(r["return_mean"], 1 if tied_wins else -1)
            self.assertEqual(r["optimal"], count)
            self.assertEqual(r["covered"], count)
            self.assertEqual(r["coverage"], 1)
            self.assertEqual(r["target_mass"], 0.75 if tied_wins else 1)
            self.assertEqual(r["weighted_return"], 0.5 if tied_wins else -1)
            self.assertEqual((r["regret"], r["severe"], r["worst"]), (0, 0, 0))
            self.assertEqual(r["waves"], (b + 1) * count // n)
            self.assertEqual(r["physical"], (b + 1) * count)
            self.assertEqual(r["logical"], 4 * count)
            self.assertEqual(r["expansions"], 3 * count)
            self.assertEqual(r["terminal"], count)
            self.assertEqual(r["estimated"], 3 * count)
            self.assertEqual(r["padding"], (b - 3) * count)
            self.assertEqual(r["effective_batch"], Fraction(4 * n, b + 1))
            self.assertEqual(r["estimated_batch"], Fraction(3 * n, b + 1))
        for r in tables["agreement"]:
            self.assertTrue(
                r["binary_identical"] and r["discrete_identical"] and r["equal_return"]
            )
            self.assertIsNone(r["worst_root"])
            self.assertIsNone(r["first_difference"])

    def test_regressions_despite_zero_mean_loss(self):
        expected, labels = fixture()
        for i in (4, 8):
            change(expected[1, 32, "queue", i], 0, 3)
        for i in (12, 16):
            change(expected[1, 32, "replay", i], 0, 3)
        change(expected[1, 32, "queue", 28], 0, 2)
        expected[1, 32, "queue", 4]["visits"] = [0, 0, 0, 32] + [0] * 61
        tables = quality.tables(dict(reversed(expected.items())), labels)
        cell = {"n": 1, "budget": 32, "empty": 4}
        r = pick(tables["agreement"], left="queue", right="replay", **cell)
        self.assertEqual((r["actions"], r["visits"]), (5, 5))
        self.assertEqual((r["better"], r["worse"], r["severe"]), (2, 2, 2))
        self.assertEqual((r["mean_loss"], r["worst_loss"], r["worst_root"]), (0, 2, 4))
        self.assertFalse(
            r["equal_return"] or r["discrete_identical"] or r["binary_identical"]
        )
        s = pick(tables["quality"], mode="queue", **cell)
        self.assertEqual(
            (s["regret"], s["optimal"], s["severe"]), (Fraction(1, 4), 14, 2)
        )
        self.assertEqual((s["covered"], s["coverage"]), (15, Fraction(15, 16)))

    def test_different_tied_choices_and_a_draw(self):
        expected, labels = fixture()
        labels[67][2] = 0
        change(expected[32, 128, "bridge", 64], 3, 2)
        change(expected[32, 128, "capture", 64], 4, 2)
        rows = quality.tables(expected, labels)["agreement"]
        cell = {"n": 32, "budget": 128, "empty": 8}
        r = pick(rows, left="replay", right="bridge", **cell)
        self.assertEqual((r["worst_root"], r["worst_loss"], r["severe"]), (67, 1, 0))
        self.assertEqual(r["mean_loss"], Fraction(1, 64))
        r = pick(rows, left="capture", right="eager", **cell)
        self.assertTrue(r["equal_return"])
        self.assertFalse(r["discrete_identical"])
        self.assertEqual(r["first_difference"], 68)

    def test_signed_zero_and_continuous_columns(self):
        expected, labels = fixture()
        expected[1, 128, "replay", 0]["value"][1] = -0.0
        q = expected[1, 128, "queue", 8]
        q["value"][1], q["policy_value"][0], q["qvalues"][3] = 0.5, -0.125, 0.25
        q["improved"][1:3] = [0.3125, 0.4375]
        rows = quality.tables(expected, labels)["agreement"]
        cell = {"n": 1, "budget": 128, "empty": 4}
        r = pick(rows, left="replay", right="bridge", **cell)
        self.assertEqual(
            (r["first_difference"], r["real_roots"], r["value_max"]), (0, 1, 0)
        )
        self.assertFalse(r["binary_identical"])
        self.assertTrue(r["discrete_identical"] and r["equal_return"])
        r = pick(rows, left="queue", right="capture", **cell)
        self.assertEqual((r["value_max"], r["improved_max"]), (0.5, 0.0625))
        self.assertEqual((r["policy_value_max"], r["qvalues_max"]), (0.125, 0.25))

    def test_match_by_visit_and_localize_terminal_changes(self):
        expected, labels = fixture()
        q = expected[32, 32, "eager", 32]
        q["trace"][0][11][-1] = True
        q["trace"][1][11][0] = 2
        q["trace"][2][14] = None
        q["terminal"] += 1
        q["logical"] -= 1
        q["padding"] += 1
        rows = quality.tables(expected, labels)["agreement"]
        r = pick(rows, n=32, budget=32, empty=4, left="eager", right="bridge")
        self.assertEqual(
            (r["traces"], r["rows"], r["terminal"], r["terminal_events"]), (2, 1, 1, 3)
        )
        self.assertEqual(
            (r["only_left"], r["only_right"], r["changed_events"]), (1, 2, 1)
        )
        self.assertEqual((r["first_trace_root"], r["first_visit"]), (43, 0))
        self.assertTrue(r["equal_return"])
        self.assertFalse(r["discrete_identical"])

    def test_incomplete_panel_duplicate_request_and_bad_counters(self):
        expected, labels = fixture()
        row = expected.pop(next(iter(expected)))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            quality.tables(expected, labels)
        for update in ({"audit": False}, {"start": 1}, {"padding": 0}, {"terminal": 0}):
            with self.assertRaises(ValueError):
                quality.tables({0: row | update}, labels)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            quality.tables({0: row, 1: row}, labels)
        with self.assertRaisesRegex(ValueError, "label"):
            quality.tables(expected, labels[:-1])
        labels[91][3] = True
        with self.assertRaisesRegex(ValueError, "invalid mover"):
            quality.tables(expected, labels)


if __name__ == "__main__":
    unittest.main()
