"""Check trace association and gradient statistics on synthetic and archived data."""

import contextlib
import copy
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import activity
import summary

P = "CUPTI_ACTIVITY_KIND_"
SCHEMA = f"""
CREATE TABLE StringIds(id, value);
CREATE TABLE {P}MEMCPY(start, end, globalPid, correlationId, graphNodeId, copyKind, bytes);
CREATE TABLE {P}KERNEL(start, end, globalPid, correlationId, graphNodeId, shortName, demangledName);
CREATE TABLE {P}GRAPH_TRACE(start, end, globalPid, correlationId, graphId);
CREATE TABLE {P}RUNTIME(start, end, nameId, correlationId, returnValue);
INSERT INTO StringIds VALUES (1, 'cuGraphLaunch'), (3, 'kernel'), (4, 'adam_0123abcd'), (5, 'loss');
"""


def trace(path, nodes, edit=""):
    """Write 72 groups of 1000 nanoseconds, each with two graphs, then apply an SQL edit."""
    copies, work, calls = [], [], []
    for g in range(72):
        t, a, b = g * 1000, g * 10 + 1, g * 10 + 2
        copies += [
            (t + 100, t + 110, 7, 0, None, 1, 560),
            (t + 800, t + 900, 7, 0, None, 2, 140),
        ]
        calls += [(t + 120, t + 130, 1, a, 0), (t + 140, t + 150, 1, b, 0)]
        if nodes:
            work += [
                (t + 300, t + 420, 7, a, 1, 3, 4),
                (t + 380, t + 450, 7, a, 2, 3, 4),
            ]
            work += [(t + 500, t + 700, 7, b, 1, 5, 5)]
        else:
            work += [(t + 300, t + 450, 7, a, 1), (t + 500, t + 700, 7, b, 2)]
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
        kind = "KERNEL" if nodes else "GRAPH_TRACE"
        for table, data in (("MEMCPY", copies), (kind, work), ("RUNTIME", calls)):
            marks = ",".join("?" * len(data[0]))
            db.executemany(f"INSERT INTO {P}{table} VALUES ({marks})", data)
        db.commit()
        db.executescript(edit)


class Activity(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_valid_groups(self):
        folders = [self.root / "graph", self.root / "node"]
        for nodes, folder in enumerate(folders):
            folder.mkdir()
            for name in ("jax", "rust"):
                trace(folder / f"{name}.sqlite", nodes)
        result = activity.summarize(*folders)
        # The transfers take 10 and 100 nanoseconds. The graphs take 350.
        operators = {
            "graph": {"graph_1": (64, 9600), "graph_2": (64, 12800)},
            "node": {"adam": (128, 12160), "loss": (64, 12800)},
        }
        copies = {"memcpy_htod": (64, 640), "memcpy_dtoh": (64, 6400)}
        for detail, busy, overlap, count in (
            ("graph", "covered_ns", 0, 128),
            ("node", "busy_ns", 40 * 64, 192),
        ):
            gpu = {busy: 460 * 64, "uncovered_ns": 540 * 64, "overlap_ns": overlap}
            gpu |= {
                "graph_union_ns": 350 * 64,
                "graph_events": count,
                "other_events": 128,
            }
            for r in result[detail].values():
                self.assertEqual(r["span_ns"], 64000)
                self.assertEqual(r["graph_launches"], {"total": 128, "per_group": 2})
                self.assertEqual(r["gpu"], gpu)
                ops = {k: (v["calls"], v["ns"]) for k, v in r["operators"].items()}
                self.assertEqual(ops, operators[detail] | copies)
        with self.assertRaisesRegex(ValueError, "unexpected trace granularity"):
            activity.summarize(*reversed(folders))

    def test_rejects_damage(self):
        graph, kernel, copies, api = (
            P + k for k in ("GRAPH_TRACE", "KERNEL", "MEMCPY", "RUNTIME")
        )
        swap = "UPDATE {} SET correlationId=412-correlationId WHERE correlationId IN (201,211)"
        lost = f"DELETE FROM {copies} WHERE start=30800;"
        spare = f"INSERT INTO {copies} VALUES (71950,71990,7,0,NULL,2,140)"
        node = f"INSERT INTO {kernel} VALUES (30300,30450,7,301,1,3,4)"
        whole = f"INSERT INTO {graph} VALUES (30300,30450,7,301,1)"
        for i, (nodes, edit, message) in enumerate(
            (
                (0, swap.format(graph), "launch and execution in different groups"),
                (1, swap.format(kernel), "launch and execution in different groups"),
                (0, lost, "expected 72 ordered"),
                (0, lost + spare, "one 560B upload and 140B readback"),
                (0, node, "either graph or node"),
                (1, whole, "either graph or node"),
                (
                    0,
                    f"DELETE FROM {graph} WHERE correlationId=301",
                    "without matching GPU work",
                ),
                (1, f"DELETE FROM {kernel} WHERE start=30380", "graph activities vary"),
                (
                    0,
                    f"UPDATE {api} SET start=31160,end=31170 WHERE correlationId=301",
                    "launches vary",
                ),
            )
        ):
            with self.subTest(nodes=nodes, edit=edit):
                path = self.root / f"{i}.sqlite"
                trace(path, nodes, edit)
                with self.assertRaisesRegex(ValueError, message):
                    activity.audit(path)


class Gradient(unittest.TestCase):
    def test_archive(self):
        for name, size in (("pilot", 1), ("gradient", 12)):
            path = summary.ARCHIVE / f"{name}.jsonl"
            result = summary.gradient(summary.rows(path), size)
            reports = [json.loads(s)["report"] for s in path.read_text().splitlines()]
            for task, width in (("lake", 35), ("cliff", 8)):
                runs = [r["gradient_live_ns"] for r in reports if r["task"] == task]
                self.assertEqual(len(runs), size)
                stats = []
                for arm, key in enumerate(("gradient", "live")):
                    blocks = [sorted(x[arm] for x in r) for r in runs]
                    # Medians average ranks 32 and 33 of 64. Nearest-rank p95 is rank 61.
                    p50, p95 = (
                        [(b[31] + b[32]) / 2 for b in blocks],
                        [b[60] for b in blocks],
                    )
                    rate = median(64e9 * width / sum(b) for b in blocks)
                    want = {"p50_ms": median(p50) / 1e6, "p95_ms": median(p95) / 1e6}
                    for k, v in (want | {"updates_s": rate}).items():
                        self.assertTrue(
                            math.isclose(result[task][key][k], v, rel_tol=1e-12), k
                        )
                    stats.append((p50, p95))
                for i, key in enumerate(("median", "p95")):
                    x = sorted(
                        a / b for a, b in zip(stats[0][i], stats[1][i], strict=True)
                    )
                    got = result[task]["gradient_over_live"][key]
                    self.assertAlmostEqual(got["median_ratio"], median(x), places=12)
                    # The two tails omit 2 * (1+12+66) / 4096 of 12 fair signs.
                    self.assertEqual(
                        got["interval"], (x[2], x[9]) if size == 12 else None
                    )
                    higher = sum(r > 1 for r in x)
                    tail = sum(math.comb(size, k) for k in range(higher, size + 1))
                    self.assertEqual(
                        (got["higher"], got["p"]), (higher, tail / 2**size)
                    )

    def test_rejects_bad_records(self):
        good = summary.rows(summary.ARCHIVE / "pilot.jsonl")
        for edit, message in (
            (lambda d, r: d.pop(), "incomplete Rust panel"),
            (lambda d, r: d.reverse(), "wrong Rust case"),
            (lambda d, r: d[0].update(exit=1), "bad round"),
            (lambda d, r: r.update(close=False), "wrong Rust case"),
            (lambda d, r: r.update(target=math.nan), "bad gap"),
            (lambda d, r: r.update(online=3e-5), "Rust gate failed"),
            (lambda d, r: r["gradient_live_ns"].pop(), "bad timing block"),
            (
                lambda d, r: r["gradient_live_ns"][3].__setitem__(1, 0),
                "bad timing block",
            ),
        ):
            data = copy.deepcopy(good)
            edit(data, data[0]["report"])
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                summary.gradient(data, 1)
        with self.assertRaisesRegex(ValueError, "repeated field"):
            summary.rows(SimpleNamespace(read_text=lambda: '{"round":1,"round":1}'))


class Panels(unittest.TestCase):
    def test_processes_are_the_unit_of_comparison(self):
        data = summary.rows(summary.ARCHIVE / "pairs.jsonl")
        result = summary.panels(data)
        for panel, count in ((61, 1), (65, 7)):
            self.assertEqual(result[panel]["distinct"], count)
            self.assertEqual(result[panel]["max_changed"], 0)
            self.assertEqual(result[panel]["passed"], 12)
        self.assertEqual(result[65]["rust_over_jax"]["median"]["p"], 1 / 4096)
        self.assertEqual(result[70]["first_bad"], [192, 197, None, 197])
        self.assertNotIn("rust_over_jax", result[70])
        self.assertEqual(result[70]["max_changed"], 8)
        data[0]["pass_gate"] = False
        self.assertNotIn("rust_over_jax", summary.panels(data)[61])

    def test_corruption(self):
        for edit, message in (
            (lambda r: r.update(pair=2), "pair order"),
            (lambda r: r.update(rust_rss_kib=0), "bad RSS"),
            (lambda r: r["rust_ns"].pop(), "bad group times"),
            (lambda r: r["jax_ns"].append(1), "bad group times"),
            (lambda r: r.update(pass_gate=True, first_bad=2), "bad failure step"),
            (
                lambda r: r["policy"]["online"]["jax"].update(mean=2.0),
                "different returns",
            ),
        ):
            data = summary.rows(summary.ARCHIVE / "pairs.jsonl")
            edit(data[0])
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                summary.panels(data)


if __name__ == "__main__":
    unittest.main()
