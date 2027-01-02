# usage: python3 -BS test_review.py [--worker PATH]
"""Check histories, exact scoring, joint gates, and the optional Rust worker."""

import hashlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

from analysis import BUDGETS, ERROR, PAIRS, choose, contrast, costs, gates, upper
from collect import PRELIM, ranges
from review import expect
from scoring import (
    HERE,
    METHODS,
    best,
    direct,
    exact,
    integrate,
    paired_prefix,
    realized,
    series,
)


def smoke(worker):
    for blind in (True, False):
        args = [worker, "19405000", "2"] + (["blind"] if blind else [])
        rows = io.BytesIO(subprocess.run(args, capture_output=True, check=True).stdout)
        for seed in (19405000, 19405001):
            for law in ("sudden", "noisy") if blind else ("sudden",):
                list(series(seed, law, blind, rows.readline, True))
        if rows.read():
            raise ValueError("extra synthetic rows")
    print("Checked synthetic validation and blind streams under both budgets")


class ReviewTests(unittest.TestCase):
    def test_known_continuation(self):
        from worlds import INDEX, difference

        key = (2, 1, 1, 0)
        table = [0] * 170
        self.assertEqual(difference(key, 0, [1], table), -6)
        table[INDEX[3, 1, 3, 0]] = 1
        self.assertEqual(difference(key, 0, [1], table), -13)
        table[INDEX[3, 1, 3, 1]] = 1
        self.assertEqual(difference(key, 0, [1], table), -4)

    def test_ranges(self):
        a, b = (bytes([k]) * 32 for k in (1, 2))
        draw = f"a\t{a.hex()}\nb\t{b.hex()}\n"
        protocol = " ".join(
            f"{tag} uses `{hashlib.sha256(raw).hexdigest()}`"
            for tag, raw in zip("AB", (a, b), strict=True)
        )
        self.assertEqual(len(ranges(draw, protocol, "")), 4)
        with self.assertRaises(ValueError):
            ranges(draw, protocol, draw)
        with self.assertRaises(ValueError):
            ranges(draw[::-1], protocol, "")
        with self.assertRaises(ValueError):
            expect(HERE, PRELIM)

    def test_only_visited_actions(self):
        self.assertEqual(best(8, 8, 0, -1), 1)
        self.assertEqual(best(8, 0, -1, 0), 0)
        self.assertEqual(best(8, 2, 12, 4), 0)
        self.assertEqual(best(8, 2, 12, 5), 1)

    def test_exact_and_observed_returns(self):
        votes = (0,) * 170
        seen = realized(((0, 0, 0),) * 8)
        self.assertEqual(integrate(exact(0, 0, 100), votes, None), (1.0, 0.0, 0.0))
        self.assertEqual(integrate(seen, votes, None), (1.0, 0.0, 0.0))
        self.assertEqual(
            integrate(exact(100, 100, 100), votes, [True] * 170), (0.0, 1.0, 1.0)
        )
        for v in direct((56, 47, 123)):
            self.assertEqual(
                integrate(exact(70, 75, 65), tuple(64 * x for x in v), None)[1], 0.0
            )

    def test_additional_paired_worlds(self):
        left = (0,) * 8
        right = (0, 0, 0, -36, -36, 0, -36, -180)
        paired_prefix(2, left, right)
        with self.assertRaises(ValueError):
            paired_prefix(2, left, (*right[:3], -35, *right[4:]))

    def test_cold_opening_sensitivity(self):
        policy = tuple(v * 64 for v in direct((0, 0, 0))[0])
        flipped = (policy[0], 0, *policy[2:])
        law = exact(80, 75, 75)
        base, _, _ = integrate(law, policy, None)
        other, _, _ = integrate(law, flipped, None)
        self.assertAlmostEqual(base - other, 0.1375)

    def test_cost_and_selection(self):
        self.assertEqual(choose(dict.fromkeys(METHODS, 0)), METHODS[0])
        deployed = costs(PRELIM)["deployment.tsv"].splitlines()
        for i, n in enumerate(BUDGETS):
            rows = [s.split("\t") for s in deployed[1:] if int(s.split("\t")[0]) == n]
            steps = {r[1]: int(r[9]) for r in rows}
            self.assertEqual(steps["wide"], steps["aligned"])
            self.assertEqual(steps["mixed"], 8 * (3008, 5120)[i])
            self.assertEqual(steps["greedy"], 0)
            self.assertLess(steps["immediate"], steps["wide"])

    def test_multiplicity_and_severity(self):
        self.assertEqual(len(set(PAIRS)), 20)
        self.assertAlmostEqual(ERROR, 0.025 / 160)
        self.assertAlmostEqual((1 - upper(0)) ** 384, ERROR)
        self.assertLess(upper(5), 0.05)
        self.assertGreater(upper(6), 0.05)
        samples = [[0.0] * 8] * 768
        key = ("sudden", 8, "mean", "mixed")
        self.assertEqual(contrast(key, samples)[2], (False, True))
        samples[0] = [-1 / 32] + [0.0] * 7
        self.assertEqual(contrast(key, samples)[1].split("\t")[4], "0")
        samples[0] = [-0.04] + [0.01] * 7
        self.assertEqual(contrast(key, samples)[1].split("\t")[4], "1")
        self.assertFalse(contrast(key, [[0] * 8] * 384 + [[1] * 8] * 384)[2][0])

    def test_one_failed_baseline_blocks_the_joint_claim(self):
        flags = {
            (s, n, m, r): (True, True)
            for s in ("sudden", "noisy")
            for n in BUDGETS
            for m, r in PAIRS
        }
        flags["noisy", 16, "aligned", "fixed"] = (True, False)
        self.assertEqual(
            [v.split("\t")[-1] for v in gates(flags).splitlines()[1:]],
            ["1", "1", "1", "0", "0", "0"],
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        smoke(Path(sys.argv[2]))
    else:
        unittest.main()
