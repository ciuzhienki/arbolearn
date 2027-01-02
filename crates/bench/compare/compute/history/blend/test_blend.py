"""Check masking, held-out assignments, split fitting, costs, and paired inference."""

import io
import math
import subprocess
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import blend as b
import check as c
import gate
from screen import collect


def plan():
    bits = int.from_bytes(b.struct.pack("<d", 1.5), "little")
    return 3, 0, 144, 3, 40, 1, bits, 3, 40, 65


class BlendTests(unittest.TestCase):
    def test_latent_assignments_and_nested_support(self):
        jobs = list(next(b.bases("a", "unit")))
        rows = [b.Job(*jobs, v, False) for v in b.VIEWS]
        left, _, right, shuffle, transfer = rows
        self.assertEqual(left.anchors, tuple(range(5)))
        self.assertEqual(c.rank(left.query), 1)
        self.assertEqual(c.rank(tuple(reversed(left.query))), -1)
        self.assertTrue(all(sum(row.limits()) == 30 * 672 for row in rows))
        levels = [
            {i for i, n in enumerate(row.limits()) if n}
            for row in (left, transfer, right)
        ]
        self.assertTrue(levels[0] <= levels[1] <= levels[2])
        old = shuffle.seeds
        other = replace(shuffle, seeds=(*old[:5], 7, *old[6:8], 8))
        rules = {(shuffle.fit.task, t): plan() for t in b.BUDGETS}
        self.assertNotEqual(shuffle.query, other.query)
        self.assertEqual(shuffle.args(rules), other.args(rules))
        original = bytes(range(96))
        displayed = bytes(b.m.reindex(original, shuffle.query, 6))
        self.assertEqual(c.physical(displayed, shuffle.query), original)
        with self.assertRaisesRegex(ValueError, "no blind labels"):
            next(b.probes("a", "pilot"))

    def test_worker_modes_and_witness(self):
        rules = {(task, t): plan() for task in b.TASKS for t in b.BUDGETS}
        with tempfile.TemporaryDirectory() as folder:
            worker = Path(folder).resolve() / "worker"
            subprocess.run(
                ["rustc", *collect.FLAGS, "worker.rs", "-o", worker],
                cwd=b.HERE,
                check=True,
            )
            jobs = [next(b.jobs("d1", "unit")), next(b.jobs("validation", "unit"))]
            for fit, seeds in list(b.bases("a", "unit"))[:2]:
                jobs.append(b.Job(fit, seeds, "transfer", False))
            inputs = [
                (j.seeds[0], b.e.laws(j.fit.task, j.fit.support), j.limits(), True)
                for j in jobs
            ]
            counts = b.recount(inputs)
            for job in jobs:
                proc = subprocess.run(
                    [worker, *map(str, job.args(rules))],
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(len(proc.stderr.split()), 85)
                raw = io.BytesIO(proc.stdout)
                header = job.header(rules)
                self.assertEqual(raw.read(len(header)), header)
                for t in b.BUDGETS:
                    row = b.decode(raw, job, t, plan(), next(counts))
                    self.assertEqual(len(row.policies), 157 if job.development else 7)
                self.assertFalse(raw.read())
            self.assertIsNone(next(counts, None))

    def test_fit_and_tie_handling(self):
        self.assertEqual(
            b.quality(
                (0.0, 0.125, 0.25, 0.75, 1.0),
                [(k % 3 + k * 1e-14, 0, 1) for k in range(90)],
            ),
            0.0,
        )
        self.assertEqual(len(set(b.CANDIDATES)), 157)
        self.assertEqual(gate.winner([0, 1e-10], range(2)), 0)
        self.assertEqual(gate.winner([0, 1.01e-10], range(2)), 1)
        data = [
            gate.Scores(
                1 + q % 2, q, tuple(float(k == 4 + int(q >= 4)) for k in range(157))
            )
            for q in range(8)
        ]
        controls, idx, _ = gate.optimize(data, data)
        self.assertEqual(idx, 3)
        self.assertEqual(b.route(controls, 2, 3)[0], 4)
        self.assertEqual(b.route(controls, 1, 4)[0], 5)
        cov = [replace(r, coverage=1 + int(r.quality >= 4)) for r in data]
        self.assertEqual(gate.optimize(cov, cov)[1], 1)
        same = [replace(r, values=data[0].values) for r in data]
        self.assertEqual(gate.optimize(same, same)[1], 0)
        self.assertIsNone(gate.split(2, [same[0]] * 8))
        table = [(k / 2, k % 3 / 3) for k in range(36)]
        pi = [k % 3 for k in range(12)]
        self.assertAlmostEqual(gate.exterior(pi, table), gate.forward(pi, table))

    def test_comparisons_and_safety(self):
        self.assertEqual(c.tail(0, 0), 1)
        self.assertEqual(c.tail(2, 1), Decimal("0.5"))
        self.assertEqual(c.tail(4, 1), Decimal("0.1875"))
        self.assertGreater(c.tail(2048, 0), 0)
        self.assertLess(c.upper(4, 2048), 0.01)
        self.assertGreater(c.upper(5, 2048), 0.01)
        self.assertAlmostEqual(c.upper(0, 2048), 1 - c.ALPHA ** (1 / 2048))
        self.assertAlmostEqual(c.upper(2047, 2048), (1 - c.ALPHA) ** (1 / 2048))
        self.assertEqual(c.upper(2048, 2048), 1)
        self.assertEqual(
            c.verdict(0, 0, 0, 0.01, 0.01, 0.01, c.tail(18, 0), 0), "shortfall"
        )
        self.assertEqual(c.verdict(0.001, 0.01, 0.01, 0, 0, 0, 1, 0.01), "return_risk")
        self.assertEqual(c.verdict(-0.0005, 0, 0, 0.02, 0.02, 0.02, 0, 0), "open")
        self.assertEqual(c.verdict(0.01, 0.01, 0, 0, 0, 0, 1, 0), "open")
        self.assertTrue(all(math.isfinite(c.optimum(t)) for t in b.TASKS))
        cases = {name: ([0.0] * 2048, (), (), (), [1] * 2048) for name in b.POLICIES}
        cases["adaptive"] = ([0.025] * 2048, (), (), (), [0] * 2048)
        choices = [tuple(range(7))] * 2048
        first = list(c.compare((), choices, cases))
        self.assertEqual(len(first), 9)
        self.assertEqual(first[0][0][-2:], ("both", "open"))
        cases["adaptive"], cases["fixed"] = cases["fixed"], cases["adaptive"]
        reverse = next(c.compare((), choices, cases))
        self.assertEqual(reverse[0][-2:], ("open", "both"))
        self.assertEqual(reverse[1][-4], -0.025)

    def test_costs_and_missing_archive(self):
        panels = {
            k: {
                "table_bytes": 1440,
                "ns": {"recovery_transfer": {"336": dict.fromkeys(b.TIMERS, 1024)}},
            }
            for k in b.BLIND
        }
        rows = {
            (("recovery", "transfer", 336), "adaptive"): Counter({3: 1024, 40: 1024})
        }
        header, row = c.costs(panels, {("recovery", 336): plan()}, rows)
        cost = dict(zip(header, row, strict=True))
        self.assertEqual(cost["draws"], 10080)
        self.assertEqual(cost["neural_rows"], 96)
        self.assertEqual(cost["table_rows"], 48)
        self.assertEqual(cost["averages"], 2)
        self.assertEqual(cost["target_rows"], 260)
        self.assertEqual(cost["dev_labels"], 3096576)
        self.assertEqual(sum(c.tuning("pooled", 336)), 0)
        self.assertEqual(c.tuning("table", 336)[2], 0)
        self.assertEqual(c.tuning("neural", 672)[2], 512)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                c.review(path)
            for name in b.FILES:
                (path / name).touch()
            with (
                patch.object(b, "manifest", return_value="altered"),
                patch.object(Path, "read_text", return_value="reference"),
                self.assertRaisesRegex(ValueError, "archive mismatch"),
            ):
                c.review(path)


if __name__ == "__main__":
    unittest.main()
