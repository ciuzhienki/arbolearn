"""Exercise every session and the review paths on a CPU, without attachments."""

import contextlib
import copy
import itertools
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import check
import comparison
import execute
import link
import plan as p
import runtime
from plan import d

REFERENCE = [[0.0] * 66] * 2


def fake(job):
    rows = {"1": {"0": [0] * 66}, "32": {str(i): [0] * 66 for i in range(32)}}
    cases = []
    for case in job["cases"]:
        runs = []
        sizes = case["requests"]
        for ids in sizes:
            rows[str(len(ids))].update((str(i), [0] * 66) for i in ids)
        for route in case["order"]:
            count = len(sizes)
            elapsed = (10, 11, 7, 13)[route]
            n = 2 if case["name"] == p.ALT else 1
            runs.append(
                {
                    "route": route,
                    "wall": count * elapsed + 1,
                    "ends": [elapsed * (i + 1) for i in range(count)],
                    "allocations": (0, n, n, count)[route],
                    "captures": n if route == 2 else 0,
                    "replays": count - n if route == 2 else 0,
                }
            )
        cases.append({"name": case["name"], "runs": runs})
    return {
        "math": job["math"],
        "restart": job["restart"],
        "load": 100,
        "direct": [50, 30],
        "plans": [
            [n, 0, 3, 1024, 33544 * n + (256 if job["math"] == "winograd" else 0)]
            for n in (1, 32)
        ],
        "cases": cases,
        "scores": rows,
    }


class Sessions(unittest.TestCase):
    def test_private_hook(self):
        saved = d.load(p.HERE / "worker.json")
        self.assertEqual(saved["worker"], d.sha(p.HERE / "worker.rs"))
        self.assertEqual(d.sources(), (p.HOST / "source.sha256").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            main = link.stage(Path(tmp))
            files = [f for f in main.parent.rglob("*") if f.is_file()]
            self.assertEqual(d.digest(d.listing(files, main.parent)), saved["modules"])
        self.assertEqual(p.sources(), (p.HERE / "source.sha256").read_bytes())

    def test_balanced_routes_and_panel(self):
        sessions = requests = rows = 0
        jobs = p.jobs()
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertNotEqual(a["math"], b["math"])
            self.assertEqual(a["cases"], b["cases"])
            self.assertEqual(len(a["cases"]), 1)
        for job in jobs:
            for case in job["cases"]:
                k = len(case["order"])
                sessions += k
                requests += k * len(case["requests"])
                rows += k * sum(map(len, case["requests"]))
                if case["name"] == p.ALT:
                    self.assertEqual({len(ids) for ids in case["requests"]}, {1, 32})
                    self.assertTrue(
                        all(
                            len(a) != len(b)
                            for a, b in itertools.pairwise(case["requests"])
                        )
                    )
                small = [a[0] for a in case["requests"] if len(a) == 1]
                self.assertEqual(len(set(small)), len(small))
                big = [ids for ids in case["requests"] if len(ids) == 32]
                for j in range(0, len(big), 8):
                    self.assertCountEqual(
                        itertools.chain.from_iterable(big[j : j + 8]), range(256)
                    )
                    for batch in big[j : j + 8]:
                        self.assertEqual([i % 32 for i in batch], list(range(32)))
        self.assertEqual(
            (len(jobs), sessions, requests, rows), (64, 208, 19712, 325248)
        )
        for key in p.FIXED:
            self.assertCountEqual([p.order(i, key) for i in range(6)], d.ORDERS)
        for start in (0, 4):
            orders = [p.order(i, p.ALT) for i in range(start, start + 4)]
            self.assertCountEqual(
                (ab for order in orders for ab in itertools.pairwise(order)),
                itertools.permutations(range(4), 2),
            )
            for column in zip(*orders, strict=True):
                self.assertCountEqual(column, range(4))

    def test_separating_processes_preserves_the_reviewed_cases(self):
        old = [
            {"math": mode, "restart": i, "cases": p.cases(i)}
            for i in range(8)
            for mode in (d.MATH if i % 2 == 0 else d.MATH[::-1])
        ]
        self.assertEqual(
            d.digest(d.canonical(old)),
            "b0dab50b4b4557ce864e5e7df263958e0c4ae838ecefbd5de7445f08716f8569",
        )

        def expanded(jobs):
            return sorted(
                d.canonical([job["math"], job["restart"], case])
                for job in jobs
                for case in job["cases"]
            )

        self.assertEqual(expanded(p.jobs()), expanded(old))

    def test_sensor_errors_keep_their_positions(self):
        status = {
            "complete": True,
            "features_ns": 1,
            "stage_ns": 1,
            "stop": 200,
            "after": {"devices": 1, "compute": 0},
            "monitor": {"state": "exited"},
            "samples": [
                [1, "10,110,20,200"],
                [55, "unavailable"],
                [56, "0,nan,30,500"],
                [80, "10,120,35,900"],
            ],
        }
        claim = {"start": 1, "utc_ns": 1, "board": {"memory.total": "6144"}}
        self.assertEqual([row[0] for row in check.telemetry(status, claim)], [1, 80])
        status["samples"][1][0] = 61
        with self.assertRaisesRegex(ValueError, "sensor clock"):
            check.telemetry(status, claim)

    def test_closed_time_and_tail_warning(self):
        direct = {"ends": [100, 200], "wall": 210}
        fast_returns = {"ends": [50, 100], "wall": 250}
        pair = comparison.compare([(fast_returns, direct)] * 6)
        self.assertEqual((pair["sustained_open"], pair["passes"]), (1, 0))
        spike = {"ends": [120, 160], "wall": 161}
        pair = comparison.compare([(spike, direct)] * 6)
        self.assertEqual(
            (
                pair["passes"],
                pair["sustained_open"],
                pair["tail_warning"],
                pair["slower_5pct"],
            ),
            (1, 2, 1, 6),
        )
        near = {"ends": [90, 175], "wall": 208}
        self.assertFalse(
            comparison.compare([(near, direct)] * 5 + [(spike, direct)])["passes"]
        )
        always = {"ends": [30, 250], "wall": 260}
        self.assertIsNone(comparison.compare([(always, direct)] * 6)["sustained_open"])

    def test_omission_gate_and_ties(self):
        def wall(n):
            return {"ends": [10, 20], "wall": n}

        base = [20000, 1000, 1000, 1000, 10000, 10000]
        cand = [1000, 900, 900, 900, 9990, 9990]
        pairs = list(zip(map(wall, cand), map(wall, base), strict=True))
        row = comparison.compare(pairs)
        self.assertLess(row["ratio"], 0.90)
        self.assertEqual(row["median_ratio"], 0.90)
        self.assertLess(row["worst_ratio"], 1)
        self.assertGreater(row["worst_omit_one"], 0.95)
        self.assertEqual(row["passes"], 0)
        tie = comparison.compare([(wall(50), wall(100))] * 5 + [(wall(100), wall(100))])
        self.assertEqual(
            (tie["passes"], tie["slower_sessions"], tie["tied_sessions"]), (0, 0, 1)
        )

    def test_startup_and_alternating_shapes(self):
        pairs = []
        for i in range(8):
            latencies = [10 if len(idx) == 1 else 20 for idx in p.requests(i, p.ALT)]
            pairs.append(
                (
                    {"ends": list(itertools.accumulate(latencies))},
                    {"ends": list(itertools.accumulate([15] * 128))},
                )
            )
        parts = {
            (row["rows"], row["use"]): row for row in comparison.phases(p.ALT, pairs)
        }
        for n, slower in ((1, 0), (32, 512)):
            self.assertEqual(parts[n, "all"]["slower"], slower)
            for stage, count in (("first", 8), ("second", 8), ("later", 496)):
                self.assertEqual(parts[n, stage]["requests"], count)
        job = p.jobs()[-1]
        raw = fake(job)
        single = next(
            record for record in raw["cases"][0]["runs"] if record["route"] == 3
        )
        single["captures"] = 1
        with self.assertRaisesRegex(ValueError, "graph usage"):
            check.service(raw, job)

    def test_reject_bad_worker_receipts(self):
        job = p.jobs()[0]
        raw = fake(job)
        case = raw["cases"][0]
        seen = {}
        check.validate(raw, job, REFERENCE, seen)
        with self.assertRaisesRegex(ValueError, "reference error"):
            check.validate(raw, job, [[1.0] * 66] * 2, {})
        for key, bad in (
            ("wall", 1),
            ("ends", [1] * 32),
            ("captures", 1),
            ("replays", 1),
            ("route", 1),
        ):
            original = case["runs"][0]
            case["runs"][0] = {**original, key: bad}
            with self.assertRaises(ValueError):
                check.validate(raw, job, REFERENCE, seen)
            case["runs"][0] = original
        for change in (
            lambda r: r["scores"]["32"].pop("10"),
            lambda r: r["scores"]["1"]["0"].__setitem__(6, 1),
            lambda r: r["scores"]["32"]["10"].__setitem__(65, 0x7F800000),
            lambda r: r["plans"][1].__setitem__(4, 1),
            lambda r: r["cases"][0]["runs"].reverse(),
            lambda r: r["scores"]["1"]["0"].__setitem__(65, 0x40000000),
            lambda r: r["plans"][0].__setitem__(2, 4),
        ):
            bad = copy.deepcopy(raw)
            change(bad)
            with self.assertRaises(ValueError):
                check.validate(bad, job, REFERENCE, seen)

    def test_full_synthetic_collection_and_review(self):
        idle = {"devices": 1, "compute": 0}

        def run(_binary, _cpu, path):
            start = time.monotonic_ns()
            d.save(path / "results.json", fake(d.load(path / "job.json")))
            return {
                "start": start,
                "stop": time.monotonic_ns(),
                "exit": 0,
                "cpu_ns": 100,
                "rss_kib": 500,
            }

        def monitor(_cpu, status):
            status["monitor"] = {"state": "unavailable"}
            return contextlib.nullcontext()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "identity", return_value={"panel": d.digest(b"features")}),
            patch.object(d, "features", return_value=b"features"),
            patch.dict(d.forward.source.FILES, {"final.f32": d.digest(b"weights")}),
            patch.object(d.forward, "reference", return_value=REFERENCE),
            patch.object(execute, "core", side_effect=lambda i: [i, 0, i]),
            patch.object(
                execute.monitor, "board", return_value={"memory.total": "6000"}
            ),
            patch.object(runtime, "idle", return_value=idle),
            patch.object(runtime, "libraries", return_value=runtime.LIBS),
            patch.object(execute.host, "sampling", side_effect=monitor),
            patch.object(execute, "run", side_effect=run) as caller,
        ):
            root = Path(tmp)
            d.write(root / "worker", b"worker")
            d.write(root / "final.f32", b"weights")
            d.save(
                root / "build.json",
                {**d.load(p.HERE / "worker.json"), "binary": d.digest(b"worker")},
            )
            out = root / "records"
            execute.collect(root, root, out, 1, 2, True)
            self.assertEqual(caller.call_count, 64)
            tables = check.rebuild(out, root, True)
            for key, count in (
                ("resources", 64),
                ("blocks", 208),
                ("screen", 10),
                ("pairs", 34),
                ("prefixes", 144),
                ("phases", 96),
                ("monitor", 1),
            ):
                self.assertEqual(len(tables[key + ".tsv"].splitlines()), count + 1)
            with self.assertRaisesRegex(ValueError, "wrong review mode"):
                check.rebuild(out, root, False)
            with self.assertRaises(FileExistsError):
                execute.collect(root, root, out, 1, 2, True)
            caller.side_effect = TimeoutError
            failure = root / "failed"
            with self.assertRaises(TimeoutError):
                execute.collect(root, root, failure, 1, 2, True)
            self.assertEqual(d.load(failure / "status.json")["failure"]["job"], 0)
            self.assertEqual(caller.call_count, 65)


if __name__ == "__main__":
    unittest.main()
