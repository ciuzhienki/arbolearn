"""Check the cost ledger and rejection paths without generated quote books."""

import csv
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import ledger
import plan as p
import results
import review


def proof(count):
    return {
        **{k: p.sha(b"test") for k in ("book", "static", "initial", "max", "answers")},
        "counts": [count] * 10,
    }


class Tests(unittest.TestCase):
    def test_development(self):
        tasks = p.jobs(True)
        self.assertEqual(len(set(tasks)), 77)
        self.assertEqual({t.key for t in tasks}, {p.DEV_CASE})
        self.assertEqual({(t.n, t.w) for t in tasks}, {(64, 257)})
        self.assertEqual(set(p.DELTA), {"update", "maxupdate"})
        self.assertEqual(set(p.INDEXED), {"tree", "maxtree"})
        self.assertEqual(set(p.MAX), {"max", "skipmax", "maxupdate", "maxtree"})

    def test_batch(self):
        for n, w, expected in ((1024, 257, 1022), (4096, 65, 4038)):
            job = p.Job("sample", n, w, "cluster", "tree")
            complete = n // w
            touched = (n + w - 1) // w
            count = [n, touched, complete, expected, 0, 0]
            review.check_counts(job, proof(count))
            self.assertEqual(ledger.work(job, count)[-2:], [n, expected])
            count[3] += 1
            with self.assertRaises(ValueError):
                review.check_counts(job, proof(count))
            count[3] -= 1
            update = job._replace(method="update")
            self.assertEqual(ledger.work(update, count)[-2:], [n + n % w, 0])

    def test_sparse_length(self):
        job = p.Job("sample", 4, 65, "cluster", "oracle")
        lanes = bytes([0, 0, 1]) * 260

        def run(indices):
            wire = b"".join(struct.pack("<I", 16 * i + 1) for i in indices)
            return ledger.counts(job, lanes, bytearray(260), wire, bytes(4 * 60))

        self.assertEqual(run([0, 1, 2, 3])[:3], [4, 1, 0])
        for bad in (
            [1, 2, 3],
            [1, 2, 3, 4],
            [0, 1, 3, 4],
            [0, 1, 1, 3],
            [0, 1, 3, 260],
        ):
            with self.assertRaises(ValueError):
                run(bad)

    def test_winners(self):
        job = p.Job("sample", 7, 3, "spread", "update")
        count = [7, 7, 0, 12, 3, 1]
        review.check_counts(job, proof(count))
        self.assertEqual(ledger.work(job, count), [28, 0, 3, 4, 3, 23, 0])
        max_only = job._replace(method="maxupdate")
        self.assertEqual(ledger.work(max_only, count), [28, 0, 1, 6, 1, 17, 0])
        with self.assertRaises(ValueError):
            review.check_counts(job._replace(feed="raise"), proof(count))
        count[5] = 4
        with self.assertRaises(ValueError):
            review.check_counts(job, proof(count))

    def test_process(self):
        job = p.Job("sample", 1, 3, "hold", "max")
        reference = {"evidence": proof([0] * 6)}
        self.assertEqual(job.size, 248)
        text = "setup\t4\t20\t20\t30\t24\t5\n"
        for tick in range(10):
            text += f"call\t{tick}\t20\t15\t5\t30" + "\t0" * 7 + "\n"
        text += f"save\t{job.size}\t9\n"
        proc = {
            "start": 101,
            "end": 1001,
            "cpu": 800,
            "exit": 0,
            "rss": 3800,
            "stderr": p.sha(b""),
            "stdout": p.sha(text.encode()),
        }
        item = {
            "job": list(job),
            "audit_ns": 10,
            "hash": p.sha(b"test"),
            "raw": text,
            "process": proc,
        }
        sample = review.check(job, item, reference, 100)
        data = results.summary(job, sample, reference["evidence"]["counts"])
        self.assertEqual(data["first_ns"], 75)
        self.assertEqual(data["first_three_ns"], 85)
        self.assertEqual(data["resolved"], 0)
        tiny = text.replace("setup\t4\t20\t20", "setup\t0\t0\t0").replace(
            "20\t15\t5", "0\t0\t0"
        )
        raw = review.parse(job, tiny, reference["evidence"])
        short = results.summary(job, {**sample, **raw}, reference["evidence"]["counts"])
        self.assertEqual(short["resolved"], 0)
        ratio, steady = results.compare({"x": short, "y": short}, "x", ("y",))
        self.assertIsNone(steady)
        self.assertEqual(ratio["cold_ratio"], "")
        for j in range(3, 10):
            row = {
                **sample,
                "timer": 1,
                "calls": [[20, 100, 5, 30] + [0] * 7 for _ in range(10)],
            }
            counts = reference["evidence"]["counts"]
            self.assertEqual(results.summary(job, row, counts)["resolved"], 1)
            row["calls"][j][1:3] = [0, 0]
            self.assertEqual(results.summary(job, row, counts)["resolved"], 0)
        row["calls"][-1][1] = 100
        row["timer"] = 0
        self.assertEqual(results.summary(job, row, counts)["resolved"], 0)
        for invalid in (
            {**item, "hash": p.sha(b"other")},
            {**item, "process": {**proc, "start": 1}},
            {**item, "process": {**proc, "end": 600}},
            {**item, "process": {**proc, "rss": p.RSS}},
            {**item, "process": {**proc, "stderr": p.sha(b"message")}},
        ):
            with self.assertRaises(ValueError):
                review.check(job, invalid, reference, 100)
        for malformed in (
            text[:-1],
            text + text,
            text.replace("call\t2", "call\t3"),
            text.replace("248", str(1 << 64)),
            text.replace("30\t24", "29\t24"),
        ):
            with self.assertRaises(ValueError):
                review.parse(job, malformed, reference["evidence"])

    def test_pairing(self):
        job = p.Job("sample", 1, 3, "spread", "oracle")
        item = {"evidence": proof([1, 1, 0, 2, 0, 0])}
        other = {"evidence": proof([1, 1, 0, 0, 0, 0])}
        mapping = {job: item, job._replace(feed="hidden"): other}
        review.cross(mapping)
        other["evidence"]["answers"] = p.sha(b"changed")
        with self.assertRaises(ValueError):
            review.cross(mapping)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(ValueError, "record set"):
                review.inspect(path, {})
            p.save(path / "failed.json", {"index": 0})
            with self.assertRaisesRegex(ValueError, "partial"):
                review.inspect(path, {})

    def test_screen(self):
        rows, refs = {}, {}
        item = {
            "calls": [[20, 90, 12, 17] + [0] * 7] * 10,
            "timer": 2,
            "proc": {"start": 1, "end": 1200, "cpu": 1020, "rss": 12},
        }
        for key in (
            "generation",
            "prepare",
            "initial",
            "storage",
            "output",
            "audit_ns",
            "write",
        ):
            item[key] = 15
        for n, w in p.PRIMARY:
            for key in ("a", "b", "c", "d"):
                for feed in ("refresh", "spread", "cluster"):
                    ref = p.Job(key, n, w, feed, "oracle")
                    refs[ref] = {"evidence": proof([0] * 6)}
                    for method in ("oracle", *p.METHODS):
                        time = {
                            "joint": 90,
                            "tree": 80,
                            "update": 65 if feed == "spread" else 110,
                        }.get(method, 100)
                        rows[ref._replace(method=method)] = {
                            **item,
                            "calls": [[20, time, 12, 17] + [0] * 7] * 10,
                        }
        tables = results.analyze(rows, refs, False)
        gates = list(
            csv.DictReader(tables["gates.tsv"].decode().splitlines(), delimiter="\t")
        )
        self.assertEqual(
            [r["outcome"] for r in gates], ["candidate", "no_advantage"] * 2
        )
        self.assertEqual(len(tables["fastest.tsv"].splitlines()), 49)

    def test_thresholds(self):
        limit = Fraction(4, 5)
        self.assertEqual(results.verdict([limit] * 4, limit), "candidate")
        self.assertEqual(results.verdict([limit, None, 1, 2], limit), "unresolved")
        self.assertEqual(results.verdict([1] * 4, limit), "no_advantage")
        self.assertEqual(results.verdict([limit] * 3 + [1], limit), "unresolved")
        a = {"first_three_ns": 45, "median_ns": 9}
        b = {"first_three_ns": 40, "median_ns": 11}
        self.assertEqual(results.interval(a, b), "from_6")
        self.assertEqual(results.interval(b, a), "through_5")


if __name__ == "__main__":
    unittest.main()
