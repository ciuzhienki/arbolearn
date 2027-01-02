# usage: python3 -BS test_normalize.py [--worker PATH]
"""Exercise the paired design with analytical examples and optional synthetic fits."""

import argparse
import json
import subprocess
import sys
import unittest
from pathlib import Path

from normalize_design import ALL, STOPS, TASKS, N, d, schedule, transferred

# isort: split
from inspect_fit import counts, dates, predict
from report import Report, changes, direction, paired, passes, traffic

WORKER = None


class Screen(unittest.TestCase):
    def test_arm_rotation(self):
        for j in (1, 8):
            for positions in zip(*(schedule(i) for i in range(j, j + 7)), strict=True):
                self.assertEqual(sorted(positions), list(range(7)))
        self.assertEqual(schedule(8), [0, 6, 5, 4, 3, 2, 1])
        self.assertEqual(len(transferred()), 3)

    def test_copy_at_group_boundary(self):
        ends = [252, 504]
        days = sorted(set(dates(252) + dates(504)))
        for i in range(7):
            expected = 0
            clock = [1, 1, 14, 14, 14, 14, 100][i]
            for step in range(504):
                if i >= 4 and (step == 0 or step in days or step % clock != 0):
                    expected += 1
            self.assertEqual(counts(ends, 504, i), (len(days), 504 // clock, expected))

    def test_interaction_and_conflicting_halves(self):
        row = dict.fromkeys(ALL, 0.0)
        row.update(M1=2.0, N1=3.0, N14=2.0, M14=0.0)
        self.assertEqual(changes([row], ("N1-M1", "N14-M14")), [-1.0])
        self.assertTrue(passes([0.001] * 64, 0.0))
        self.assertFalse(passes([-0.001] * 32 + [0.004] * 32, 0.0))
        self.assertEqual(direction([-0.001] * 32 + [0.004] * 32), "unclear")

    def test_constant_hidden_shift(self):
        w = [0.0] * 227
        w[96:128] = [1.0, 3.0] * 16
        w[128:224:3] = [1.0 / 32] * 32
        w[225] = 2.5
        other = w.copy()
        other[96:128] = [2.0, 4.0] * 16
        read = lambda w: tuple(predict(w, [0.0]))
        self.assertNotEqual(d.e.panel.policy(read(w)), d.e.panel.policy(read(other)))
        affine = [1.0] * 32 + [0.0] * 32
        self.assertEqual(read(w + affine), read(other + affine))

    def test_joint_filters(self):
        means = []
        for task in TASKS:
            base = dict.fromkeys(ALL, 0.0)
            base["N1"] = 0.001 if task == TASKS[0] else -0.025
            means.append(base)
        cells = {
            (task, stop): [means[i]] * N
            for i, task in enumerate(TASKS)
            for stop in STOPS
        }
        tables = paired(cells)
        results = tables["summary.tsv"].splitlines()
        self.assertEqual([r.split("\t")[-1] for r in results[1:]], ["1", "0", "0"])
        self.assertIn(f"{TASKS[1]}\tN1\tM1\t64\t64", tables["joint.tsv"])
        first = tables["pairs.tsv"].splitlines()[1].split("\t")
        self.assertEqual(first[-2:], ["positive", "favored"])
        self.assertAlmostEqual(float(first[-3]), 0.001)
        self.assertAlmostEqual(float(first[-4]), 0.001)

    def test_work_accounting(self):
        rows = traffic({task: [[252, 504], [253, 505]] for task in TASKS}).splitlines()
        for row in rows[1:]:
            fields = dict(zip(rows[0].split("\t"), row.split("\t"), strict=True))
            updates = int(fields["updates"])
            self.assertEqual(
                int(fields["forward_rows"]),
                50 * updates + int(fields["extra_selector_rows"]),
            )
            self.assertEqual(
                int(fields["audit_updates"]), 252 if fields["stop"] == "early" else 504
            )

    def test_worker(self):
        if not WORKER:
            self.skipTest("pass --worker for the synthetic restart and Double tests")
        for task, ends in [("recovery", [252, 505]), ("throughput", [253, 504])]:
            req = {
                "order": schedule(1),
                "throughput": task == "throughput",
                "ends": ends,
                "seeds": [11, 20, 38, 204],
                "witness": True,
            }
            line = subprocess.check_output(
                [WORKER, "--self-test"], input=d.jsonline(req).encode()
            )
            self.assertTrue(line.startswith(b"lag result "))
            sample = json.loads(line[11:])
            cost = sample.pop("cost")
            report = Report()
            report.record(task, req, sample, cost, True)
            self.assertEqual(len(report.entries), 16)
            arms = sample["arms"]

            def rejects(row, key, bad, task=task, req=req, sample=sample, cost=cost):
                saved = row[key]
                row[key] = bad
                with self.assertRaises(ValueError):
                    Report().record(task, req, sample, cost, True)
                row[key] = saved

            rejects(sample["outcomes"], 0, sample["outcomes"][0] ^ 1)
            for bad in (0x7FC00000, 0x7F800000, 0xBF800000):
                rejects(arms[0]["losses"], 1, bad)
            rejects(arms[0]["windows"][1]["target"], 0, 0)
            rejects(arms[4]["samples"][0], 0, 1)
            rejects(arms[4]["windows"][1]["u"][0], 0, 0)
            rejects(arms[0], "id", 2)
            rejects(sample["initial"], 0, 0)
            rejects(arms[5]["windows"][0], "selectors", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    WORKER = parser.parse_args().worker
    unittest.main(argv=sys.argv[:1])
