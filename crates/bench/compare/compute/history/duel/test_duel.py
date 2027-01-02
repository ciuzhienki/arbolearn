# usage: python3 -BS test_duel.py [--worker PATH]
"""Analytical and synthetic checks for the affine head comparison."""

import argparse
import json
import subprocess
import unittest
from pathlib import Path

from check_duel import choice, inspect
from duel_design import TASKS, environment, jobs
from duel_tables import Report, contrasts, gate, paired

# isort: split
from dispatch import line, run

WORKER = None


class Design(unittest.TestCase):
    def test_grids(self):
        for task in TASKS:
            train = environment(task, "seen")
            unseen = environment(task, "new")
            self.assertEqual((train.n, unseen.n), (49, 42))
            self.assertFalse(set(train.states) & set(unseen.states))
            for model in (train, unseen):
                self.assertAlmostEqual(
                    model.evaluate(list(map(choice, model.truth))), model.top
                )
                if task == "Pairs":
                    self.assertTrue(all(abs(sum(q)) < 1e-12 for q in model.truth))
        self.assertAlmostEqual(environment("Courier", "seen").top, 0.8323808372307256)

    def test_actions_and_jobs(self):
        self.assertEqual(choice([3.0, 3.0] + [1.0] * 6), 0)
        work = jobs()
        self.assertEqual(len(work), 24)
        for j in range(12):
            self.assertEqual(
                {req["order"][j] for _, _, req in work[:12]}, set(range(12))
            )

    def test_paired_risk(self):
        recipes = contrasts(((1, "L"), (5, "L"), (9, "U")))
        self.assertEqual(recipes[2][1], (9, "L"))
        self.assertEqual(recipes[5][1:], ((9, "L"), (0, "L")))
        values = {
            (idx, "L", k, "new"): (0.0, z)
            for k in (120, 288)
            for idx, z in ((1, 0.0), (9, -0.10))
        }
        self.assertEqual(paired([values], (9, "L"), (1, "L"), "new")["severe"], 1)
        cells = {
            (t, k): {"early": 0.02, "late": 0.02, "scores": [0.02] * 12, "severe": 0}
            for t in TASKS
            for k in ("D-Q", "D-B", "D-Q@Q")
        }
        self.assertTrue(all(gate(cells).values()))
        cells["Courier", "D-B"]["severe"] = 2
        self.assertFalse(gate(cells)["safety"])

    def test_tie_ignores_interpolation(self):
        r = Report()
        vals = {
            (i, u, k, "seen"): (0.0, 0.5)
            for i in range(12)
            for u in "LU"
            for k in (120, 288)
        }
        for t in TASKS:
            r.tasks[t] = [vals]
        self.assertEqual(r.select()[0], [(0, "L"), (4, "L"), (8, "L")])

    def test_cpu(self):
        if not WORKER:
            self.skipTest("supply --worker for gradient, folding and restart checks")
        req = {
            "seeds": [11, 20, 38],
            "task": "Courier",
            "screen": False,
            "order": [0, 4, 8],
        }
        result = json.loads(
            subprocess.check_output([WORKER, "--self-test"], input=line(req).encode())
        )
        self.assertAlmostEqual(result["impulses"][2][0], 2.74982, places=5)
        self.assertLess(result["rounding"][1]["max"], 1e-5)
        out, timer = run(WORKER, req)
        self.assertEqual(len(inspect(req, out, timer)[0]), 24)
        out["arms"][1]["windows"][0]["mean"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "folded mean"):
            inspect(req, out, timer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    WORKER = parser.parse_args().worker
    unittest.main(argv=["duel"])
