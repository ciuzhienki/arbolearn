"""Check the response rule, fixed panel alignment, and archive reconstruction."""

import math
import unittest
from io import StringIO
from unittest.mock import Mock, patch

import evidence
import response


def sample():
    meta = {
        "trust": 2.4874589109586456,
        "draws": 128,
        "roots": 1,
        "visited_m": 8,
        "paths": 64,
    }
    row = {
        **meta,
        "seed": 31849000,
        "a_rows": 128,
        "m_rows": 128,
        "transitions": 8192,
        **dict.fromkeys(response.WEIGHTS, 0),
        "s1": 1,
        "edges": 128,
        "coverage": 8,
        "first_error": 0,
        "mixed_error": 0,
        "weight": 1,
        "flat": 1,
        "reduced": 0,
        "changes": 0,
        "traces": "",
    }
    for arm in response.ARMS:
        row[arm] = response.reset_return("Contracts", row["seed"], "000000000")
        row["p" + arm] = "000000000"
    return meta, row


def fixture():
    trace = "0:1:0.375:0:48:0.5:1:-2:0.25:1:48:0.16666666666666666:0:1:0.75"
    trace += ":2:16:0.16666666666666666:0:0:-1:3:16:0.16666666666666666:0:0:-1"
    fit = {
        "trust": math.log(3) * math.sqrt(3) / 4,
        "seed": 31849000,
        "roots": 11,
        "weight": 10.375,
        "flat": 0,
        "changes": 1,
        "reduced": 1,
        "traces": trace,
    }
    fit.update({"p" + a: "1" for a in response.ARMS})
    fit["pMP"] = "0"
    return trace, fit


class Response(unittest.TestCase):
    def test_centering_and_identity_on_unchanged_backups(self):
        a = {"first": 1, "ordinary": 3, "mixed": 2}
        b = {"first": 3, "ordinary": 9, "mixed": 6}
        self.assertEqual(evidence.response([a, b]), (0.5, False))
        self.assertEqual(evidence.response([a, b | {"mixed": 20}]), (1.0, False))
        self.assertEqual(evidence.response([a, b | {"ordinary": 5}]), (1.0, True))
        self.assertEqual(evidence.response([a]), (1.0, True))

    def test_a_weaker_prior_can_change_play_but_cannot_reinstate_a_loser(self):
        trace, fit = fixture()
        [parsed] = evidence.verify("Lake", fit, {})
        self.assertEqual(parsed["weight"], 0.375)
        self.assertEqual(parsed["picks"]["MD"], 1)
        for change in (
            {"pMQ": "0"},
            {"pMA": "0"},
            {"pMV": "0"},
            {"pMP": "1"},
            {"pMD": "3"},
            {"reduced": 0},
            {"flat": 11},
            {"weight": 1},
            {"traces": ""},
            {"traces": trace.replace("0.375", "0.25")},
            {"traces": trace.replace(":48:", ":47:", 1)},
            {"traces": trace.replace("0.5:1:", "0.5:0.2:")},
            {"traces": trace.replace("0.25:", "nan:")},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evidence.verify("Lake", fit | change, {})

    def test_old_controls_are_implicit_but_still_checked_against_logs(self):
        meta, row = sample()
        base = {
            k: row[k]
            for k in (*response.WORK, *response.WEIGHTS, "AP", "pAP", "MP", "pMP")
        }
        for ref in (base, {}):
            full, saved = response.decode(
                "Contracts", row["seed"], meta, ref, row, False
            )
            self.assertEqual(saved["MD"], "AP")
            self.assertEqual("MP" in saved, not ref)
            self.assertEqual(
                response.decode("Contracts", row["seed"], meta, ref, saved, True),
                (full, saved),
            )
            with self.assertRaisesRegex(ValueError, "forward"):
                response.decode(
                    "Contracts", row["seed"], meta, ref, saved | {"MA": "MD"}, True
                )
        for k, v in (
            ("seed", 1),
            ("edges", 127),
            ("s1", 0.8),
            ("draws", 64),
            ("trust", 0),
            ("mixed_error", 1e-6),
            ("AP", 1.0),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                response.decode(
                    "Contracts", row["seed"], meta, base, row | {k: v}, False
                )

    @patch.object(response, "N", 1)
    @patch.object(response, "TASKS", ("Contracts",))
    def test_only_complete_panels_can_share_a_log(self):
        _, row = sample()
        header = "response,task," + ",".join(response.FIELDS) + "\n"
        line = (
            "response,Contracts,"
            + ",".join(str(row[k]) for k in response.FIELDS)
            + "\n"
        )
        second = line.replace("31849000", "31850000")

        def read(log):
            path = Mock()
            path.open.return_value = StringIO(log)
            return response.load(path, list(response.FRESH))

        self.assertEqual(len(read(header + line + header + second)), 2)
        for log in (
            line + header + second,
            header + line,
            header + line + header + line,
            header + second + header + line,
        ):
            with self.assertRaises(ValueError):
                read(log)

    def test_the_screen_uses_paired_changes_and_distinct_loss_sets(self):
        _, base = sample()
        first = min(response.FRESH)
        data = [(-2, 0), (0, -3), (-1, -1), (0, 0)]
        rows = [
            base | {"seed": i, "AP": 0, "MP": m, "MD": d}
            for i, (m, d) in enumerate(data, first)
        ]
        out = {"panels": [], "pairs": []}
        response.panel("Contracts", first, rows, out)
        [summary] = out["panels"]
        self.assertTrue(summary["count_ok"])
        self.assertFalse(summary["downside_ok"])
        self.assertFalse(summary["pass"])
        self.assertEqual(summary["avoided_seeds"], str(first))
        self.assertEqual(summary["new_seeds"], str(first + 1))
        paired = out["pairs"][-1]
        self.assertEqual((paired["arm"], paired["base"]), ("MD", "MP"))
        self.assertEqual((paired["mean"], paired["losses"]), (-0.25, 1))
        self.assertEqual(paired["losing_seeds"], str(first + 1))


if __name__ == "__main__":
    unittest.main()
