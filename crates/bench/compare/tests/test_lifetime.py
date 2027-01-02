"""Offline fixtures for the continuous training memory gate."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

import lifetime


def run(rss=(100, 101, 105, 125, 500, 700), recorded=True):
    phases = ["baseline", "train", "train", "train", "first_eager", "next_eager"]
    records = []
    previous = 0
    for i, end in enumerate([0, 1024, 4096, 16384, 16385, 16401]):
        records.append(
            {
                "model": "mlp",
                "recorded": recorded,
                "phase": phases[i],
                "rate": 0.0003,
                "rows": 7,
                "loss": 0.5,
                "updates": end + 32,
                "measured_updates": end,
                "calls": end - previous,
                "elapsed_ns": (end - previous) * 1000,
                "rss_kib": rss[i],
                "hwm_kib": max(rss[: i + 1]),
                "allocator": None,
            }
        )
        previous = end
    return records


class Lifetime(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "lifetime-sample.json"

    def invoke(self, records, *args):
        self.path.write_text(json.dumps({"samples": records}), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = lifetime.main([str(self.path), *args])
            except SystemExit as failure:
                self.assertEqual((failure.code, out.getvalue()), (2, ""))
                raise
        return status, list(csv.DictReader(io.StringIO(out.getvalue()))), err.getvalue()

    def test_budget_is_opt_in_inclusive_and_uses_both_slopes(self):
        records = run()
        limit = "--max-sustained-rss-kib"
        status, rows, err = self.invoke(records)
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(
            [r["sustained_rss_kib"] for r in rows], ["", "", "", "16", "", ""]
        )
        self.assertEqual(rows[3]["late_rss_kib"], "20")
        self.assertEqual(rows[3]["rss_delta_kib"], "25")
        self.assertEqual(rows[3]["live_bytes"], "")
        self.assertEqual([r["phase"] for r in rows[-2:]], ["first_eager", "next_eager"])
        self.assertEqual(self.invoke(records, limit, "16"), (0, rows, ""))
        status, failed, err = self.invoke(records, limit, "15")
        self.assertEqual((status, failed), (1, rows))
        self.assertIn("sample mlp recorded=True", err)
        self.assertIn("16 KiB exceeds 15 KiB", err)

    def test_one_peak_and_eager_transition_do_not_trip_gate(self):
        for peak in (1, 2, 3):
            rss = [100, 100, 100, 100, 900, 1000]
            rss[peak] = 800
            status, rows, _ = self.invoke(run(rss), "--max-sustained-rss-kib", "0")
            self.assertEqual(status, 0)
            self.assertEqual(rows[3]["sustained_rss_kib"], "0")
            self.assertEqual(rows[3]["hwm_kib"], "800")

    def test_named_log_and_bundle_keep_modes_and_pool_separate(self):
        log = self.path.with_suffix(".log")
        records = run(recorded=False)
        for row in records:
            row["allocator"] = {
                "allocations": 2,
                "live_bytes": 64,
                "padding_bytes": 0,
                "reserved_bytes": 128,
            }
        lines = ["gradient_lifetime " + json.dumps(row) for row in records]
        log.write_text(
            "test probe ... " + "\n".join(lines) + "\nok\n", encoding="utf-8"
        )
        _, rows, _ = self.invoke(run(), f"sample={log}")
        self.assertEqual(len(rows), 12)
        self.assertEqual((rows[6]["trial"], rows[6]["recorded"]), ("sample", "False"))
        self.assertEqual(
            (rows[6]["schema_version"], rows[6]["live_bytes"]), ("1", "64")
        )
        self.assertEqual(lifetime.samples("\n".join(map(json.dumps, records))), records)
        with self.assertRaisesRegex(ValueError, "failed"):
            lifetime.samples(log.read_text(encoding="utf-8") + "test result: FAILED")

    def test_inconsistent_or_incomplete_inputs_never_emit_partial_csv(self):
        for bad in (
            {},
            {"calls": True},
            {"updates": 9},
            {"loss": float("nan")},
            {"rate": 0.1},
            {"allocator": {}},
            {"recorded": 1},
            {"phase": "next_eager"},
            {"hwm_kib": 10},
        ):
            records = run()
            if bad:
                records[2].update(bad)
            else:
                records.pop()
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.invoke(run(recorded=False) + records)

    def test_partial_logs_never_join_across_processes(self):
        log = self.path.with_suffix(".log")
        log.write_text("\n".join(map(json.dumps, run()[3:])), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.invoke(run()[:3], f"sample={log}")

    def test_duplicates_and_negative_budget_are_rejected(self):
        with self.assertRaises(SystemExit):
            self.invoke(run() * 2)
        with self.assertRaises(SystemExit):
            self.invoke(run(), "--max-sustained-rss-kib", "-1")
