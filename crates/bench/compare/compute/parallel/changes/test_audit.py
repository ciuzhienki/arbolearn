"""Check clock floors, trial boundaries, and accounting without launching workers."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit
import measure
import review
import schedule as s
from schedule import base as p


def examples():
    rows = {}
    for c in s.CONTRACTS:
        for k in ("x", "y", "z"):
            for t in s.TASKS:
                for f in s.FEEDS:
                    values = (200, 100, 120, 85 if f == "single" else 125)
                    for m, value in zip(s.METHODS, values, strict=True):
                        job = s.Job(k, 3, 65, t, f, c, m)
                        rows[job] = {
                            "steady": value,
                            "resolved": int(f in ("single", "dense")),
                            "validated": value + 50,
                            "first": 300,
                            "ten": 3000,
                            "patch": 0,
                            "lost": 0,
                        }
    return rows


class Tests(unittest.TestCase):
    def test_edges(self):
        rows = examples()
        self.assertEqual(audit.verdict(rows, "three"), "pass")
        j = s.Job("x", 3, 65, "match", "single", "three", "changes")
        rows[j]["steady"] = 86
        self.assertEqual(audit.verdict(rows, "three"), "fail")
        rows[j]["resolved"] = 0
        self.assertEqual(audit.verdict(rows, "three"), "unresolved")
        rows[j._replace(feed="dense")]["steady"] = 126
        self.assertEqual(audit.verdict(rows, "three"), "fail")
        self.assertEqual(audit.verdict(rows, "max"), "pass")

    def test_resolution_after_selection(self):
        rows = examples()
        j = s.Job("x", 3, 65, "match", "single", "three", "blocks")
        rows[j]["resolved"] = 0
        self.assertEqual(audit.verdict(rows, "three"), "unresolved")
        rows[j]["resolved"] = 1
        scan = rows[j._replace(method="scan")]
        scan.update(steady=100, resolved=0)
        self.assertEqual(audit.verdict(rows, "three"), "unresolved")
        scan["resolved"] = 1
        self.assertEqual(audit.verdict(rows, "three"), "pass")
        del rows[j._replace(method="changes")]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.verdict(rows, "three")

    def test_no_promotion_from_second_stage_alone(self):
        rows = examples()
        for c in s.CONTRACTS:
            j = s.Job("x", 3, 65, "match", "dense", c, "changes")
            rows[j]["steady"] = 130
        stopped = review.tables({"a": rows})["gates.tsv"]
        self.assertEqual(stopped.count(b"not_attempted"), 2)
        rows[j]["steady"] = 120
        yes = review.tables({"a": rows, "b": examples()})["gates.tsv"]
        self.assertEqual(sum(x.endswith(b"\t1") for x in yes.splitlines()), 1)

    def test_counts(self):
        job = s.Job("x", 4, 65, "match", "cluster", "three", "oracle")
        old = bytes(260)
        changed = bytes([2, 3, 5, 7]) + bytes(256)
        before = struct.pack("<H14xI", 40, 12) * 4
        current = struct.pack("<H14xI", 50, 8) * 4
        proof = audit.counts(job, old, changed, before, current)
        self.assertEqual(proof, [4, 0, 3, 0, 1])
        self.assertEqual(
            audit.work(job._replace(method="changes"), proof), [3, 0, 1, 0]
        )
        self.assertEqual(
            audit.work(job._replace(method="changes", contract="max"), proof),
            [3, 1, 0, 0],
        )
        with self.assertRaises(ValueError):
            audit.counts(job, old, bytes([0]) + changed[:-1], before, current)
        with self.assertRaises(ValueError):
            audit.counts(job, old, old, before, current)

    def test_cluster_across_rows(self):
        for n, w in ((32, 7), (31, 7), (2048, 65)):
            job = s.Job("x", n, w, "match", "cluster", "three", "oracle")
            old = bytes(n * w)
            edit = bytes([1]) * n
            size = (n + w - 1) // w
            offset = (n - size) * w
            new = bytes(offset) + edit + bytes(n * w - offset - n)
            data = bytes(n * 20)
            summary = audit.counts(job, old, new, data, data)
            full = n // w + int(2 * (n % w) >= w)
            self.assertEqual(summary, [n, full, n - size, 0, 0])
            self.assertEqual(
                audit.work(job._replace(method="changes"), summary),
                [n - size, size - full, 0, full],
            )
            with self.assertRaisesRegex(ValueError, "gap"):
                audit.counts(job, old, new[-w:] + new[:-w], data, data)

    def test_heterogeneous_cpus(self):
        info = "processor : 0\nCPU part : 0xabc\nprocessor : 1\nmodel name : generic\nCPU part : 0xd0c\n"
        self.assertEqual(s.cpu_model(1, info), "0xd0c")
        self.assertEqual(s.cpu_model(0, info), "0xabc")
        with self.assertRaisesRegex(ValueError, "missing CPU"):
            s.cpu_model(2, info)

    def test_failed_and_missing(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            with self.assertRaisesRegex(ValueError, "partial"):
                review.inspect(folder, {}, {})
            p.save(folder / "failed.json", {})
            with self.assertRaisesRegex(ValueError, "explicit"):
                review.inspect(folder, {}, {})

    def test_recover_partial_stream(self):
        lock = {"worker": {"machine": "x86_64"}}

        def stop(job, exe, tmp, start, proc):
            (tmp / "out").write_bytes(b"reading")
            (tmp / "stream.bin").write_bytes(b"partial")
            raise TimeoutError("deadline")

        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(measure, "monitor", return_value=stop),
            patch.object(s, "identity", return_value=lock),
            patch.object(s, "machine", return_value={"machine": "x86_64"}),
            patch.object(measure.os, "sched_getaffinity", return_value={6}),
            patch.object(measure.os, "nice", return_value=15),
        ):
            home = Path(path)
            destination = home / "records"
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                measure.run(home, destination, lock, True, False)
            files = p.load(destination / "failed.json")["files"]
            self.assertEqual(
                files, {"out": p.sha(b"reading"), "stream.bin": p.sha(b"partial")}
            )
            self.assertEqual(next(home.glob("case.*/out")).read_bytes(), b"reading")
            with self.assertRaises(FileExistsError):
                measure.run(home, destination, lock, True, False)
            self.assertEqual(p.load(destination / "failed.json")["files"], files)

    def test_ticket(self):
        job = s.Job("d", 1, 65, "match", "dense", "three", "oracle")
        ref = {
            "initial": p.sha(b"a"),
            "book": p.sha(b"b"),
            "max": p.sha(b"c"),
            "counts": [[65, 1, 0, 0, 0]] * 10,
        }
        raw = (
            "setup\t2\t20\t30\t70\t0\t20\t60\n"
            + "".join(f"call\t{i}\t1\t30\t50\t20\t0\t0\t0\t0\n" for i in range(10))
            + f"file\t{job.size}\t90\n"
        )
        proc = {
            "start": 5,
            "end": 4000,
            "exit": 0,
            "cpu": 1000,
            "rss": 14,
            "stdout": p.sha(raw.encode()),
            "stderr": p.sha(b""),
        }
        item = {
            "job": list(job),
            "audit_start": 4001,
            "audit": 3,
            "hash": p.sha(b"value"),
            "evidence": ref,
            "raw": raw,
            "process": proc,
        }
        got = audit.proof(job, item, {}, 2)
        self.assertEqual(
            (got["first"], got["ten"], got["validated"], got["resolved"]),
            (201, 930, 80, 1),
        )
        self.assertEqual(
            (
                got["first_service"],
                got["second_service"],
                got["third_service"],
                got["ten_checked"],
            ),
            (50, 50, 50, 900),
        )
        with self.assertRaises(ValueError):
            audit.proof(job, item, {}, 100)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            audit.proof(job, {**item, "audit_start": 3999}, {}, 2)
        for field, value in (
            ("exit", 1),
            ("end", 100),
            ("rss", p.RSS),
            ("stdout", p.sha(b"")),
        ):
            with self.assertRaises(ValueError):
                audit.proof(job, {**item, "process": {**proc, field: value}}, {}, 1)


if __name__ == "__main__":
    unittest.main()
