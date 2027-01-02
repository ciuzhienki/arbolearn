# usage: python3 -BS test_factorial.py
"""Offline checks for the exploration diagnostic."""

import csv
import math
import unittest

from capture import original, worker_text
from diagnose import alternate, estimate, prior, replay, tables, upper
from reconstruct import Given, choose
from replay import Result


class FactorialTests(unittest.TestCase):
    def test_only_exchange_two_bonuses(self):
        expected = (original.HERE / "worker.rs").read_text()
        self.assertEqual(
            worker_text().replace(
                "[(RULES[5], 3), (RULES[1], 4)]", "[(RULES[5], 4), (RULES[1], 3)]"
            ),
            expected,
        )

    def test_old_menu_equivalence(self):
        for seed in (901, 902):
            for label, _, groups, initial, zones, stages in prior.cases(seed):
                if label not in ("AE_split", "BE_together"):
                    continue
                given = Given(groups, initial, set(), ())
                for i in range(0, 384, 48):
                    tape = stages[i : i + 48]
                    results = []
                    for policy, k in (("quarter", 4), ("evidence", 3)):
                        path = alternate(
                            groups, initial, zones, tape, policy == "evidence"
                        )
                        actual = list(map(int, path))
                        results.append(actual)
                        self.assertEqual(actual, list(choose(given, policy, k, tape)))
                    if label == "AE_split" and i == 0:
                        self.assertNotEqual(*results)

    def test_reject_changed_input_or_action(self):
        case = (
            "AE_split",
            ["x"] * 8,
            tuple(range(8)),
            (0.5,) * 8,
            [0] * 4 + [1] * 4,
            [(0, (2,) * 8)] * 384,
        )
        out = "768,384,0,1152," + "0" * 384
        line = ("\t".join([*case[1], out, out]) + "\n").encode()
        self.assertEqual(replay(case, line, line)[1]["q25"].total, 768)
        for invalid in (b"y" + line[1:], line[:-2] + b"1\n"):
            with self.assertRaises(ValueError):
                replay(case, line, invalid)

    def test_directions_and_uncertainty(self):
        sign, line = estimate("x", "y", [-384, -384, -1152, -1152] * 192)
        self.assertEqual(sign, -1)
        self.assertAlmostEqual(float(line.split("\t")[5]), 1 / math.sqrt(766))
        for values in ([0] * 384 + [5] * 384, [5] * 768):
            self.assertEqual(estimate("x", "y", values)[0], 0)
        self.assertAlmostEqual((1 - upper(0)) ** 384, 0.025 / 48)
        p = upper(1)
        self.assertAlmostEqual((1 - p) ** 384 + 384 * p * (1 - p) ** 383, 0.025 / 48)
        self.assertEqual(upper(384), 1)

    def test_integer_contrasts(self):
        def result(x):
            return Result(x, 0, 0, (x,) + (0,) * 7, ())

        data = {}
        for k in prior.CELLS:
            a, b = (5, 4) if k.endswith("split") else (2, 1)
            # Both cells have interaction +1. Dividing by 384 first breaks the tie.
            obs = {
                "e25": result(a + 7),
                "q25": result(7),
                "e0": result(b),
                "q0": result(0),
            }
            data[k] = [obs] * 768
        out = tables(data)
        rows = {
            (r["cell"], r["contrast"]): r
            for r in csv.DictReader(out["contrasts.tsv"].splitlines(), delimiter="\t")
        }
        self.assertEqual(rows["AE", "interaction"]["ties"], "768")
        self.assertAlmostEqual(float(rows["AE_split", "interaction"]["delta"]), 1 / 384)
        self.assertLess(float(rows["AE_split", "interaction"]["bounded_lower"]), 0)
        summary = next(csv.DictReader(out["summary.tsv"].splitlines(), delimiter="\t"))
        self.assertAlmostEqual(float(summary["rule_average"]), 4.5 / 384)
        self.assertAlmostEqual(
            float(summary["bonus_average"]), 7.5 / 384, delta=5.001e-8
        )

    def test_reversal_and_counting(self):
        def result(x):
            return Result(x * 8, 0, 0, (x,) * 8, ())

        def trial(sign, j):
            noise = j // 2 % 2
            return {
                "e0": result(sign * (12 + noise)),
                "q0": result(0),
                "e25": result(2 + noise),
                "q25": result(0),
            }

        data = {
            k: [trial(-1 if k.endswith("together") else 1, j) for j in range(768)]
            for k in prior.CELLS
        }
        out = tables(data)
        self.assertEqual(len(out["contrasts.tsv"].splitlines()), 37)
        self.assertEqual(len(out["risks.tsv"].splitlines()), 25)
        self.assertIn("AE_together\trule0\t192\t192\t", out["risks.tsv"])
        risk = next(csv.DictReader(out["risks.tsv"].splitlines(), delimiter="\t"))
        self.assertEqual(risk["reverse_high_severe"], "192")
        self.assertEqual(risk["reverse_severe_tapes"], "3072")
        self.assertIn("0\t1\t1\t1\n", out["reversal.tsv"])
        self.assertTrue(out["reversal.tsv"].endswith("0\t0\t0\n"))


if __name__ == "__main__":
    unittest.main()
