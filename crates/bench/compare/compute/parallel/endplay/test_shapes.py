"""Check paired identities and accounting with small constructed shape replies."""

import copy
import csv
import io
import unittest
from collections import Counter

if __package__:
    from . import plan, shapes
else:
    import plan
    import shapes


def replies(requests):
    result = {}
    for r in requests:
        roots = range(r.start, r.start + r.n)
        if r.name == "X":
            result[r.key] = {"scores": {i: [1.0] * 65 + [0.0] for i in roots}}
            continue
        steps = 2 if r.name == "A" else r.budget
        tickets = steps // {"F4": 4, "F8": 8}.get(r.name, 1)
        result[r.key] = {
            "rows": {
                i: {
                    "action": 7,
                    "counts": {7: tickets // 2, 9: tickets // 2},
                    "policy": {7: 0.75, 9: 0.25},
                    "value": i / 8,
                    "transitions": steps,
                    "depth": min(4, steps),
                }
                for i in roots
            },
            "calls": [r.n] * (steps + 1),
            "terminal": 0,
            "waves": steps + 1,
            "unique": r.n * (steps + 1),
        }
    return result


def summary(requests, cpu, gpu):
    text = shapes.report(requests, cpu, gpu)
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def match(rows, **columns):
    (item,) = (r for r in rows if all(r[k] == str(v) for k, v in columns.items()))
    return item


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.requests = plan.shapes(37)
        self.cpu = replies(self.requests)
        self.gpu = copy.deepcopy(self.cpu)

    def table(self):
        return summary(self.requests, self.cpu, self.gpu)

    def test_every_contrast_covers_the_same_four_roots(self):
        rows = self.table()
        self.assertEqual(
            Counter(r["axis"] for r in rows), {"cap": 72, "batch": 62, "device": 62}
        )
        self.assertEqual({r["roots"] for r in rows}, {"4"})
        self.assertEqual(sum(r["method"] == "X" for r in rows), 4)
        self.assertTrue(
            all(r["action_changed"] == "0" for r in rows if r["method"] != "X")
        )
        self.assertEqual(
            {r["cap_right"] for r in rows if r["method"] == "A" and r["axis"] == "cap"},
            {"128"},
        )

    def test_compare_each_root_before_aggregating(self):
        # Opposite changes on two roots leave all column sums unchanged.
        rows = self.gpu["audit-K25-32-8-0-4"]["rows"]
        for i, d in ((1, 1), (2, -1)):
            rows[i].update(
                counts={7: 16 + d, 9: 16 - d}, policy={7: 0.75 + d / 8, 9: 0.25 - d / 8}
            )
            rows[i]["value"] += d / 16
            rows[i]["transitions"] += d
        rows[3]["action"] = 9
        r = match(
            self.table(),
            axis="device",
            method="K25",
            budget=32,
            cap_left=8,
            batch_left=4,
        )
        self.assertEqual(r["action_changed"], "1")
        for field in ("counts", "policy", "value", "transitions"):
            self.assertEqual(r[field + "_changed"], "2")
        self.assertEqual((r["max_count_abs"], r["max_transitions_abs"]), ("1", "1"))
        self.assertEqual(float(r["max_policy_abs"]), 0.125)
        self.assertEqual(float(r["max_value_abs"]), 0.0625)
        self.assertEqual(r["transitions_left"], r["transitions_right"])

    def test_physical_calls_and_peak_are_separate_from_waves(self):
        item = self.gpu["audit-K1-128-128-0-4"]
        item.update(calls=[4, 8, 24, 192, 256, 32], waves=5)
        r = match(
            self.table(),
            axis="cap",
            left="gpu",
            method="K1",
            budget=128,
            cap_left=1,
            batch_left=4,
        )
        self.assertEqual(
            (r["calls_left"], r["calls_right"], r["calls_delta"]), ("129", "6", "-123")
        )
        self.assertEqual((r["waves_right"], r["peak_batch_right"]), ("5", "256"))
        self.assertEqual((r["model_rows_right"], r["model_rows_delta"]), ("516", "0"))
        # A terminal-only wave submits no model rows.
        self.cpu["audit-A-0-128-0-4"].update(calls=[4], terminal=8, unique=4, waves=2)
        r = match(self.table(), axis="batch", left="cpu", method="A", cap_left=128)
        self.assertEqual((r["calls_right"], r["waves_right"]), ("1", "2"))
        self.assertEqual((r["model_rows_delta"], r["terminal_right"]), ("-8", "8"))

    def test_raw_scores_use_binary32_words_including_signed_zero(self):
        x = self.gpu["raw-X-0-1-0-4"]["scores"]
        x[0][0] += 2**-27
        x[1][64] += 2**-23
        x[2][65] = -0.0
        x[3][65] = 0.125
        r = match(self.table(), axis="device", method="X", batch_left=4)
        self.assertEqual((r["x_f32_total"], r["x_f32_changed"]), ("264", "3"))
        self.assertAlmostEqual(float(r["x_max_logit_abs"]), 2**-23, places=16)
        self.assertEqual(float(r["x_max_value_abs"]), 0.125)
        self.assertEqual((r["action_changed"], r["waves_right"]), ("NA", "NA"))
        self.assertEqual((r["model_rows_right"], r["calls_right"]), ("4", "1"))

    def test_missing_or_misaligned_replies(self):
        with self.assertRaises(ValueError):
            summary(self.requests[:-1], self.cpu, self.gpu)
        key = self.requests[0].key
        self.gpu[key]["scores"][0].pop()
        with self.assertRaises(ValueError):
            self.table()
        self.gpu[key]["scores"] = {1: [0.0] * 66}
        with self.assertRaises(ValueError):
            self.table()
        del self.gpu[key]
        with self.assertRaises(ValueError):
            self.table()


if __name__ == "__main__":
    unittest.main()
