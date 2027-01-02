"""Exercise one-way information flow, support, exact decisions, and the cost ledger."""

import io
import math
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import check as c
import masked as m
from screen import collect


class MissingTests(unittest.TestCase):
    def test_queries_never_pass_physical_maps_or_development_labels(self):
        fit = m.e.Job("throughput", 0, True, (719, 91, 22))
        job = m.Job(fit, (*fit.seeds, 71, 61, 51, 41), 2, "shuffled")
        other = replace(job, seeds=(*job.seeds[:5], 152, 154))
        self.assertNotEqual(other.gap, job.gap)
        self.assertEqual(other.args({}), job.args({}))
        self.assertEqual(other.header({}), job.header({}))
        values = bytes(range(96))
        displayed = bytes(m.reindex(values, job.gap, 6))
        self.assertEqual(c.physical(displayed, job.gap), values)

    def test_coverages_and_first_neural_witness(self):
        # Verify actions on the query coordinates without scoring a policy on hidden outcomes.
        fit = m.e.Job("recovery", 0, True, (11, 18, 25))
        jobs = [
            m.Job(fit, (*fit.seeds, 31, 32, 33, 34), k, v)
            for k in m.VISIBLE
            for v in m.PRESENTATIONS
        ]
        counts = m.counts(jobs)
        with tempfile.TemporaryDirectory() as work:
            worker = Path(work).resolve() / "worker"
            subprocess.run(
                ["rustc", *collect.FLAGS, "worker.rs", "-o", worker],
                cwd=m.HERE,
                check=True,
            )
            previous = set(range(90))
            for job in jobs:
                supported = {k for k, visible in enumerate(job.supported()) if visible}
                self.assertEqual(len(supported), job.visible * 30)
                self.assertTrue(supported <= previous)
                previous = supported
                args = job.args({})
                proc = subprocess.run(
                    [worker, *map(str, args)], capture_output=True, check=True
                )
                self.assertEqual(len(proc.stderr.split()), 1 + len(m.TIMERS) * 2)
                raw = io.BytesIO(proc.stdout)
                self.assertEqual(raw.read(m.SEED.size), job.header({}))
                self.assertEqual(raw.read(5), bytes(job.anchors))
                slots = m.reindex(m.orders(job.seeds[3]), job.anchors, 6)
                self.assertEqual(raw.read(90), bytes(a for slot in slots for a in slot))
                for t in m.BUDGETS:
                    hits = next(counts)
                    row = m.decode(raw, job, t, 0, hits)
                    self.assertEqual(len(row.query), 11)
                    self.assertEqual(len(row.train), 11)
                    if job.visible == 3:
                        self.assertEqual(row.estimates[0], row.estimates[1])
                    bad = io.BytesIO(m.CELL.pack(0.0, 0, 1))
                    with self.assertRaisesRegex(ValueError, "wrong observations"):
                        m.read_cells(bad, job, t, hits)
                self.assertFalse(raw.read())
            self.assertIsNone(next(counts, None))

    def test_local_versus_pool(self):
        raw = [(0.0, 0, 0)] * 90
        raw[:18] = [(2.0, 2, 2)] * 18
        raw[72:] = [(0.0, 0, 2)] * 18
        xs = (0.0, 0.125, 0.25, 0.75, 1.0)
        local, shared, pool = m.complete(xs, raw)
        self.assertEqual(local[36], (0.75, 0.75))
        self.assertEqual(shared[36], (0.5, 0.5))
        self.assertEqual(shared[0], (1.0, 1.0))
        self.assertEqual(pool[0], (0.5, 0.5))
        raw[72] = (0.0, 0, 0)
        local, shared, _ = m.complete(xs, raw)
        self.assertEqual(local[72], shared[72])
        self.assertEqual(local[72], (1.0, 1.0))

    def test_comparisons_and_exact_risk(self):
        self.assertEqual(len(set(c.CONTRASTS)) * 24, 576)
        self.assertAlmostEqual(c.ALPHA, 0.025 / 1152)
        for k in (0, 4, 5, 100):
            p = c.upper(k, 2048)
            self.assertEqual(p < 0.01, k <= 4)
            prob = math.fsum(
                math.comb(2048, i) * p**i * (1 - p) ** (2048 - i) for i in range(k + 1)
            )
            self.assertAlmostEqual(prob, c.ALPHA, places=12)
        self.assertEqual(c.judge(0.001, 0.005, 0.003, 0.003, 0.01, 0.0), "forward_risk")
        self.assertEqual(c.judge(-0.005, -0.001, -0.003, -0.003, 0.01, 0.0), "loss")
        self.assertEqual(c.judge(0.0005, 0.001, 0.001, 0.001, 0.0, 0.0), "open")

    def test_ledger(self):
        cell = ("throughput", "ordered", 2, 336)
        panels = {
            p: {
                "table_bytes": 1440,
                "seconds": 1.0,
                "ns": {"throughput_ordered_2": {"336": dict.fromkeys(m.TIMERS, 1024)}},
            }
            for p in m.PANELS
        }
        ledger = c.costs(panels, {cell: (2, 2)})
        fields = next(ledger)
        costs = {r[4]: dict(zip(fields, r, strict=True)) for r in ledger}
        self.assertEqual(costs["tuned"]["backups"], 18)
        self.assertEqual(costs["select"]["probe_rows"], 210)
        self.assertEqual(costs["shared"]["probe_rows"], 210)
        self.assertEqual(costs["fixed"]["probe_rows"], 0)
        self.assertEqual(costs["final"]["average_ns"], 0)
        self.assertTrue(all(r["draws"] == 10080 for r in costs.values()))
        totals = c.overhead(
            {"panels": panels, "control_seconds": 1.0, "validation_seconds": 1.0}
        )
        h = next(totals)
        dev = dict(zip(h, next(totals), strict=True))
        self.assertEqual(dev["development_draws"], 7741440)
        self.assertEqual(dev["unique_draws"], 128 * 30 * 1232)

    def test_missing_extra_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in m.FILES:
                (folder / name).write_bytes(b"")
            with (
                tempfile.TemporaryDirectory() as src,
                patch.object(m, "HERE", Path(src)),
            ):
                (m.HERE / "records.sha256").write_text("fixture")
                with self.assertRaisesRegex(ValueError, "archive mismatch"):
                    c.review(folder)
            (folder / "extra").touch()
            with self.assertRaisesRegex(ValueError, "extra records"):
                c.review(folder)
            with self.assertRaisesRegex(ValueError, "missing coverage"):
                c.review(folder / "absent")


if __name__ == "__main__":
    unittest.main()
