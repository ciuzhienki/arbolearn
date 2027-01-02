"""No attachments or hardware needed. --worker adds the CPU-only Rust fixture."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit
import collect_tail
import schedule as s
import tables
import verify
from schedule import d


class Accounting(unittest.TestCase):
    def test_order(self):
        jobs = s.jobs()
        blocks = ["".join(j["route"] for j in jobs[i : i + 4]) for i in range(0, 16, 4)]
        for row in [*blocks, *zip(*blocks, strict=True)]:
            self.assertCountEqual(row, "UDGS")
        self.assertEqual(len({b[i : i + 2] for b in blocks for i in range(3)}), 12)
        self.assertTrue(all(j["pair"][0] != j["pair"][1] for j in jobs))
        for phase in range(2):
            self.assertCountEqual(
                (jobs[i]["pair"][phase] for i in range(0, 16, 4)), "ABCD"
            )
        with self.assertRaises(ValueError):
            s.reveal("0" * 64)

    def test_panel(self):
        with patch.object(s.boards, "wdl", side_effect=AssertionError):
            roots = s.panel(bytes(32))
        self.assertEqual(len(roots), 132)
        self.assertEqual(
            len(s.boards.observations(roots)),
            sum(1 + len(s.boards.legal(x)) for x in roots),
        )
        self.assertTrue(
            all((o | p).bit_count() == 58 and passes == 0 for o, p, _, passes in roots)
        )

    def test_chunks(self):
        traces = [[0, 1]] * 32 + [[0]]
        self.assertEqual([len(a) for a, _ in audit.waves(traces, False)], [33, 32])
        rows = list(audit.waves(traces, True))
        self.assertEqual(
            rows,
            [(list(range(32)), "head"), ([32], "tail"), (list(range(32)), "whole")],
        )
        self.assertEqual(list(audit.waves([[], [], [0]], True)), [([2], "whole")])

    def test_labels(self):
        values = {k: [0] * n for k, n in audit.WIDTHS.items()}
        run = {"result": values, "events": [[]], "digest": "one", "loss": [0]}
        changed = {**run, "result": {**values, "value": [1 << 63, 0]}}
        counts = tables.compare([(run, changed)])
        self.assertEqual(counts["value_max"], 0)
        self.assertEqual(counts["same_labels"], 0)
        counts = tables.compare([(run, {**run, "digest": "two"})])
        self.assertEqual((counts["score_runs"], counts["same_labels"]), (1, 1))

    def test_spans(self):
        call = {
            "rows": 1,
            "bytes": 264,
            "ns": 1,
            "mode": "direct",
            "events": [],
            "offset": 4,
        }
        with self.assertRaises(ValueError):
            audit.scores(bytes(268), 0, call, [None], {}, False)
        scores = audit.WORDS.pack(*([0.0] * 65 + [math.nan]))
        with self.assertRaises(ValueError):
            audit.scores(scores, 0, {**call, "offset": 0}, [None], {}, False)

    def test_slots(self):
        def plan(n):
            return [n, 0, 7, 55, 4 * (n * (128 + 8192 + 66) + 64)]

        cache = {
            "plans": [plan(33), plan(7)],
            "capacity": 33,
            "workspace": 55,
            "private": [(plan(1), True), (plan(32), False)],
        }
        slots = {1: 4, 32: 1}
        self.assertEqual(
            audit.allocations(cache, [33, 7], slots, {}),
            (plan(33)[4] + 55, plan(1)[4] + plan(32)[4] + 110),
        )
        with self.assertRaises(ValueError):
            audit.allocations(cache, [33, 7], {1: 4, 32: 2}, {})
        with self.assertRaises(ValueError):
            audit.allocations({**cache, "workspace": 54}, [33, 7], slots, {})

    def test_gate(self):
        self.assertEqual(tables.screen([(90, 100)] * 4)["speed"], 1)
        self.assertEqual(tables.screen([(90, 100)] * 3 + [(100, 100)])["speed"], 0)
        pairs = [(90, 100), (99, 100), (99, 100), (20, 100)]
        self.assertGreater(tables.screen(pairs)["worst_omitted"], 0.95)
        self.assertEqual(tables.screen(pairs)["speed"], 0)

    def test_incomplete(self):
        claim = {"start": 1, "utc_ns": 1}
        status = {
            "complete": True,
            "features_ns": 1,
            "stage_ns": 1,
            "stop": 4,
            "after": {"devices": 1, "compute": 0},
            "monitor": {"state": "stopped"},
            "samples": [],
        }
        self.assertEqual(verify.telemetry(status, claim), [])
        for broken in (
            {"complete": False},
            {"failure": {}},
            {"features_ns": 0},
            {"stage_ns": -1},
            {"after": {"devices": 1, "compute": 1}},
        ):
            with self.assertRaises(ValueError):
                verify.telemetry({**status, **broken}, claim)

    def test_secondary_error(self):
        with self.assertRaises(OSError), collect_tail.preserve_error():
            raise OSError("archive")
        with self.assertRaisesRegex(TimeoutError, "worker"):
            try:
                raise TimeoutError("worker")
            finally:
                with collect_tail.preserve_error():
                    raise OSError("archive")

    def test_one_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "build"
            work.mkdir()
            first, second = root / "one", root / "two"
            first.mkdir()
            second.mkdir()
            claim = {"fresh": False, "trial": 1}
            collect_tail.register(work, first, claim)
            with self.assertRaises(FileExistsError):
                collect_tail.register(work, second, {**claim, "trial": 2})
            self.assertEqual(d.load(work / "started.json"), claim)
            self.assertFalse((second / "claim.json").exists())

    def test_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)

            def broken(binary, cpu, job):
                d.write(job / "scores.f32", b"partial")
                d.write(job / "stdout", str(job).encode())
                raise TimeoutError()

            state = {"runs": []}
            with (
                patch.object(collect_tail.runner, "run", side_effect=broken),
                self.assertRaises(TimeoutError),
            ):
                collect_tail.dispatch(tmp, tmp, tmp, 10, state)
            self.assertEqual(state["failure"]["job"], 0)
            self.assertEqual((tmp / "00.f32").read_bytes(), b"partial")
            self.assertNotIn(str(tmp), (tmp / "failure.txt").read_text())
            self.assertFalse((tmp / "01").exists())


def fixture(binary):
    roots = s.panel(bytes(32))
    encoded = s.boards.encode(roots)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        common = Path(tmp)
        d.write(common / "roots.txt", encoded)
        for i, job in enumerate(s.jobs()):
            folder = common / str(i)
            folder.mkdir()
            d.save(folder / "job.json", job)
            subprocess.run(
                [binary, "--fixture", folder],
                check=True,
                timeout=120,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            raw = json.loads((folder / "results.json").read_bytes())
            blob = (folder / "scores.f32").read_bytes()
            runs = audit.audit(raw, blob, job, roots, {}, {}, True)
            verify.replay(binary, encoded, job, raw, blob)
            stats = {"start": 1, "stop": raw["wall"] + 2, "cpu_ns": 1, "rss_kib": 1}
            records.append((tables.metrics(raw, stats, [], i, runs), runs))
    result = tables.summary(records)
    d.check(
        all(
            r["stable"] and r["split_equivalent"] and r["eligible"]
            for r in result["decision"]
        ),
        "fixture decisions",
    )
    d.check(all(tables.render(rows) for rows in result.values()), "reports")
    print("All fixture searches and CPU replays agree.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        fixture(Path(sys.argv[2]).resolve())
    else:
        unittest.main()
