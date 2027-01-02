# usage: python3 -BS test_initial.py
"""Exercise the policy controls and paired gates offline."""

import csv
import hashlib
import math
import subprocess
import sys
import unittest
from itertools import islice

from gather import ranges, worker_text
from reconstruct import Given, choose
from replay import Result
from review_initial import CELLS, check, estimate, fixed, prior, tables


def smoke(worker):
    """Check all six Rust paths independently before either panel starts."""
    proc = subprocess.run([worker, "--smoke"], check=True, capture_output=True)
    cases = [c for seed in (901, 902) for c in islice(prior.cases(seed), 2)]
    changed = 0
    for raw, case in zip(proc.stdout.splitlines(keepends=True), cases, strict=True):
        results, games, stages = check(raw, case)
        if len(results) != 3 or games > stages:
            raise ValueError("synthetic replay")
        changed += games
    if not changed:
        raise ValueError("no synthetic divergence")
    print("Replayed all three policies on both assignments and two public seeds")


class InitialTests(unittest.TestCase):
    def test_commitments(self):
        draws = [bytes([i]) * 32 for i in range(2)]
        lines = [k + "\t" + b.hex() for k, b in zip("ab", draws, strict=True)]
        text = " ".join(
            f"{k} uses `{hashlib.sha256(b).hexdigest()}`"
            for k, b in zip("AB", draws, strict=True)
        )
        self.assertEqual(ranges(lines, text, [])[0], ("a", 0, 384))
        for rows, old in [(lines, [("x", 383, 1)]), (lines[::-1], [])]:
            with self.assertRaises(ValueError):
                ranges(rows, text, old)

    def test_original_assignment(self):
        self.assertIn("[(RULES[5], 4), (RULES[2], 4), (RULES[1], 4)]", worker_text())
        _, _, g, s, z, stages = next(prior.cases(901))
        given = Given(g, s, set(), ())
        for i in range(0, 384, 48):
            tape = stages[i : i + 48]
            self.assertEqual(
                list(map(int, prior.choose(g, s, z, tape, True))),
                list(choose(given, "evidence", 4, tape)),
            )
            for w, name in ((0.25, "quarter"), (0.5, "half")):
                self.assertEqual(
                    list(map(int, fixed(g, s, z, tape, w))),
                    list(choose(given, name, 4, tape)),
                )

    def test_replay(self):
        case = (
            "AE_split",
            ["x"] * 8,
            tuple(range(8)),
            (0.5,) * 8,
            [0] * 4 + [1] * 4,
            [(0, (2,) * 8)] * 384,
        )
        plan = "768,384,0,1152," + "0" * 384
        line = ("\t".join(case[1] + [plan] * 3) + "\n").encode()
        self.assertEqual(check(line, case)[1:], (0, 0))
        for bad in [line.replace(b"1152", b"1151"), line[:-2] + b"1\n"]:
            with self.assertRaises(ValueError):
                check(bad, case)

    def test_decisions(self):
        def result(x):
            return Result(x, 0, 0, (x,) + (0,) * 7, ())

        self.assertEqual(estimate(CELLS[0], "x", [5] * 768)[0], 0)
        self.assertEqual(estimate(CELLS[0], "x", [5] * 384 + [0] * 384)[0], 0)
        self.assertLess(prior.upper(7), 0.05)
        self.assertGreater(prior.upper(8), 0.05)

        def group(sign):
            return [
                ((result(sign * (192 + (k // 2) % 2)), result(96), result(0)), 1, 1)
                for k in range(768)
            ]

        data = {c: group(1) for c in CELLS}
        out = tables(data)
        self.assertTrue(out["decisions.tsv"].endswith("1\t1\n"))
        rows = list(csv.DictReader(out["contrasts.tsv"].splitlines(), delimiter="\t"))
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[6]["ties"], "768")
        for i, r in ((0, 4), (6, 8)):
            width = float(rows[i]["bounded_upper"]) - float(rows[i]["bounded_lower"])
            self.assertAlmostEqual(
                width, 2 * r * math.sqrt(math.log(720) / 384), delta=1.001e-7
            )
        risk = next(csv.DictReader(out["risks.tsv"].splitlines(), delimiter="\t"))
        self.assertEqual(risk["reverse_low"], "192")
        data[CELLS[1]] = group(-1)
        self.assertTrue(tables(data)["decisions.tsv"].endswith("0\t0\n"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        smoke(sys.argv[2])
    else:
        unittest.main()
