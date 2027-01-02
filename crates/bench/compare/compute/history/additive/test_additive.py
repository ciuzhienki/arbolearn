# usage: python3 -BS test_additive.py [--worker PATH]
"""Analytical tests and a separate synthetic public CPU history."""

import argparse
import csv
import json
import subprocess
import unittest
from pathlib import Path

from additive_design import DUEL, EXTRA, STOPS, TERMS, N, coords, environment, jobs
from additive_tables import CORRECTED, PRIMARY, admission, paired, table
from check_additive import dates, inspect

# isort: split
from check_duel import choice
from dispatch import line, run

WORKER = None


class Additive(unittest.TestCase):
    def test_lattice(self):
        seen = set(coords(True))
        test = set(coords(False))
        self.assertFalse(seen & test)
        for i, j, _ in seen | test:
            self.assertNotEqual(6 * i % 16, 0)
            self.assertNotEqual(6 * j % 16, 0)
        for name in TERMS:
            m = environment(name, False)
            policy = list(map(choice, m.truth))
            self.assertAlmostEqual(m.evaluate(policy), m.top)
        self.assertAlmostEqual(environment("Courier3", False).top, 0.8742029571533203)

    def test_jobs(self):
        work = jobs()
        self.assertEqual(len(work), 3 * N)
        for i in range(N):
            small, wide, pairs = work[3 * i : 3 * i + 3]
            self.assertEqual(small[2]["seeds"], wide[2]["seeds"])
            self.assertNotEqual(small[2]["seeds"], pairs[2]["seeds"])
            self.assertEqual(small[2]["order"][0], i % 5)

    def test_past_costs(self):
        with (DUEL / "costs.tsv").open() as f:
            values = {
                r["fit"]: float(r["train_ns"])
                for r in csv.DictReader(f, delimiter="\t")
                if r["step"] == "288"
            }
        for h, want in [(14, EXTRA), (7, (139, 332))]:
            ratio = values["B-0.004-14"] / values[f"Q-0.004-{h}"]
            self.assertEqual(tuple(round(k * ratio) for k in STOPS), want)
        for k in EXTRA:
            self.assertEqual(sum(dates(k)), 6 * k)
            self.assertEqual(dates(k)[-1], k)

    def test_limits_and_tail(self):
        self.assertAlmostEqual(PRIMARY, 1.677926722)
        self.assertAlmostEqual(CORRECTED, 3.496159681)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            table("x x", [(1, 2)])

        def data(a, b):
            return {
                (i, k, "L"): (v, v)
                for k, x in zip(STOPS, [a, b], strict=True)
                for i, v in enumerate([x, 0.0])
            }

        sample = [data(-0.1, -0.2), data(-0.1, 0.2), data(0.2, -0.1)] + [
            data(0.03, 0.03)
        ] * 45
        self.assertEqual(paired(sample, 1, "L", STOPS)["severe"], (2, 2, 1, 3))

    def test_admission(self):
        rows = {
            (t, "Q7", "L", "equal"): {
                "mean": 0.03,
                "first": 0.04,
                "second": 0.02,
                "early": 0.01,
                "late": 0.05,
                "lower95": 0.02,
                "severe": (0, 0, 0, 0),
            }
            for t in TERMS
        }
        self.assertEqual(admission(rows)[-1], 1)
        rows["Courier3", "Q14", "U", "extra"] = rows["Courier3", "Q7", "L", "equal"] | {
            "first": -0.01
        }
        self.assertEqual(admission(rows)[-1], 0)

    def test_worker(self):
        if not WORKER:
            self.skipTest("pass --worker for the fit checks")
        req = {"seeds": [13, 22, 41], "task": "Courier3", "order": [0, 1, 2, 3, 4]}
        result = json.loads(
            subprocess.check_output([WORKER, "--self-test"], input=line(req).encode())
        )
        self.assertAlmostEqual(result["impulses"][1][0], 1.99996, places=5)
        out, timer = run(WORKER, req)
        self.assertEqual(len(inspect(req, out, timer)[0]), 36)
        out["replay"][161] ^= 1
        with self.assertRaisesRegex(ValueError, "bank order"):
            inspect(req, out, timer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    WORKER = parser.parse_args().worker
    unittest.main(argv=["additive"])
