"""Exercise the sample split, ordinary offline collection, and paired decisions."""

import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import confirm as c
import design as d
from screen import collect


class HoldoutTests(unittest.TestCase):
    def test_private_validation_stream(self):
        fit = d.e.Job("recovery", 0, False, (17, 53, 0))
        jobs = [d.Job(fit, (17, v, 53, 0)) for v in (83, 89)]
        packets = []
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp).resolve() / "worker"
            subprocess.run(
                ["rustc", *collect.FLAGS, "worker.rs", "-o", worker],
                cwd=d.HERE,
                check=True,
            )
            counts = d.counts(jobs)
            for job in jobs:
                proc = subprocess.run(
                    [worker, *map(str, job.args({}))], check=True, capture_output=True
                )
                self.assertEqual(len(proc.stderr.split()), 2 + 2 * len(d.TIMERS))
                raw = io.BytesIO(proc.stdout)
                self.assertEqual(raw.read(d.HEAD.size), job.header({}))
                records = []
                for t in d.BUDGETS:
                    start = raw.tell()
                    row = d.decode(raw, fit, t, (0, 0), counts)
                    self.assertFalse(any(row.test) or row.tables)
                    size = 7 * 31 + 9 * d.e.data.MODEL.size
                    records.append((proc.stdout[start : start + size], row))
                self.assertFalse(raw.read())
                packets.append(records)
            self.assertIsNone(next(counts, None))
        for (packet, a), (other, b) in zip(*packets, strict=True):
            self.assertEqual(packet, other)
            self.assertEqual(a.estimates[1:3], b.estimates[1:3])
            self.assertNotEqual(a.estimates[0], b.estimates[0])
            self.assertNotEqual(a.truth[1], b.truth[1])

    def test_scale_is_translation_invariant(self):
        for offset in (-9.0, 0.0, 7.0):
            fixture = [(0.5, a + offset, 0.0) for _ in range(24) for a in range(3)]
            with patch.object(d.e, "laws", return_value=fixture):
                self.assertAlmostEqual(
                    c.span(f"case{offset}"), 2 * (3 + 2 * 0.95 + 0.95**2) / 3
                )

    def test_estimate_ties_have_half_credit(self):
        values = c.ranking([0.0, 1.0, 1.0], [1.0, 1.0, 3.0], 2, 1)
        self.assertEqual(values, (1.0, 1.0, 2.0, 0.0, True, 1.5, 2))

    def test_control_order_and_change_direction(self):
        fit = d.e.Job("fixture", 0, True, (17, 53, 0))
        row = d.Record(
            fit, 336, [4, 3, 2, 1], [], [], (range(7), range(10, 17)), (), [17, 18]
        )
        with patch.object(c, "evaluate", side_effect=lambda _, action: action):
            scores = c.decisions(row, (6, 5))
        self.assertEqual(scores, (4, 3, 2, 11, 6, 0, 15, 10, 17, 18))
        self.assertEqual(scores[0] - scores[c.ALL.index("full_fixed")], -11)

    def test_risk_and_percentiles(self):
        self.assertLess(c.stats.upper(6, 2048), 0.01)
        self.assertGreater(c.stats.upper(7, 2048), 0.01)
        pairs = {("fixture", i, "fixed"): [0.001] * 2048 for i in range(36)}
        with (
            patch.object(
                c.stats, "resampled", return_value=iter([list(range(c.DRAWS))])
            ),
            patch.object(c, "span", return_value=1.0),
        ):
            rows = c.contrasts(pairs)
            header = next(rows)
            row = dict(zip(header, next(rows), strict=True))
        self.assertEqual(row["boot_low"] * c.stats.SCALE * 2048, 45)
        self.assertEqual(row["boot_high"] * c.stats.SCALE * 2048, c.DRAWS - 46)

    def test_costs_include_all_branches(self):
        ns = {
            task: {str(t): dict.fromkeys(d.TIMERS, 1024) for t in d.BUDGETS}
            for task in d.TASKS
        }
        panels = {
            name: {"ns": ns, "table_bytes": 1440, "batch_bytes": 2160, "seconds": 1.0}
            for name in d.PANELS
        }
        costs = c.costs(panels, {("recovery", 336): (0, 6)})
        keys = next(costs)
        rows = {row[2]: dict(zip(keys, row, strict=True)) for row in costs}
        self.assertEqual(rows["holdout"]["reserved_draws"], 7560)
        self.assertEqual(rows["holdout"]["training_draws"], 22680)
        self.assertEqual(rows["matched"]["ranking_draws"], 7560)
        self.assertEqual(rows["matched"]["standalone_draws"], 22680)
        self.assertEqual(rows["full_fixed"]["training_draws"], 30240)
        self.assertEqual(rows["full_fixed"]["probe_rows"], 0)
        self.assertEqual(rows["local"]["updates"], 0)
        self.assertTrue(all(row["matched_draws"] == 30240 for row in rows.values()))
        ledger = c.overhead({"panels": panels, "control_seconds": 1.0})
        keys = next(ledger)
        first = dict(zip(keys, next(ledger), strict=True))
        self.assertEqual(first["draws"], 128 * 672 * 90)
        self.assertEqual(first["target_rows"], 128 * 560)

    def test_missing_records_fail(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing holdout records"),
        ):
            c.review(Path(tmp))


if __name__ == "__main__":
    unittest.main()
