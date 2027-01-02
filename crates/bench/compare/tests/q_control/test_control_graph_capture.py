"""Whole-graph range exports with graph activity before profiler start."""

import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_profile_checks as checks
import control_profile_trace as trace


class GraphCapture(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "gpu.db"
        self.db = self.enterContext(closing(sqlite3.connect(self.path)))
        self.db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES
                (1, 'cuGraphLaunch'), (2, 'refresh_kernel_A'), (3, 'cuLaunchKernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start, end, correlationId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, nameId, correlationId);
            CREATE TABLE TARGET_INFO_SESSION_START_TIME(utcEpochNs);
            INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(10000);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1200, 1220, 2, 4);
        """)
        # Reverse insertion order. Host calls return after GPU work starts.
        self.db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(?,?,?)",
            [(i * 200 + 100, i * 200 + 180, i + 40) for i in range(5, -9, -1)],
        )
        self.db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,1,?)",
            [(i * 200 + 80, i * 200 + 105, i + 40) for i in range(5, -1, -1)],
        )
        self.db.commit()

    def test_measured_graphs_define_durations_and_clock_window(self):
        samples = [
            (9901, 9910, 500),
            (10099, 10101, 600),
            (10100, 10130, 1500),
            (11180, 11181, 700),
            (11200, 11210, 800),
        ]
        report = trace.summarize_trace(self.path, samples, whole_graph=True)
        checks.check_graphs(
            report, {"problem": {"spec": {"engine": "graph"}}}, 6, "train"
        )
        self.assertEqual(report["graphs"], trace.distribution([80] * 6))
        self.assertEqual(report["api"]["cuGraphLaunch"]["calls"], 6)
        self.assertEqual(report["gpu_span_ms"], 1120 / 1e6)
        self.assertEqual(report["graph_clocks"], [{"ms": 30 / 1e6, "sm_mhz": 1500}])
        self.assertEqual(
            trace.kernel_clocks(self.db, samples, whole_graph=True),
            report["graph_clocks"],
        )
        self.assertNotIn("gpu_busy_ms", report)
        excluded = report["excluded_graphs"]
        self.assertEqual(excluded["calls"], 8)
        self.assertEqual(excluded["total_ms"], 640 / 1e6)
        self.assertEqual(excluded["first_start_ns"], -1500)
        self.assertEqual(excluded["last_end_ns"], -20)
        self.assertEqual(excluded["matched_by"], "correlationId")
        with self.assertRaisesRegex(ValueError, "whole-graph"):
            trace.summarize_trace(self.path)

    def test_driver_launch_and_legacy_positive_only_range(self):
        self.db.executescript("""
            ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME RENAME TO CUPTI_ACTIVITY_KIND_DRIVER;
            UPDATE StringIds SET value='cudaGraphLaunch_v10000' WHERE id=1;
        """)
        report = trace.summarize_trace(self.path, whole_graph=True)
        self.assertEqual(report.pop("excluded_graphs")["calls"], 8)
        self.db.executescript("""
            DELETE FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE end < 0;
            ALTER TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE DROP COLUMN correlationId;
            ALTER TABLE CUPTI_ACTIVITY_KIND_DRIVER DROP COLUMN correlationId;
        """)
        self.assertEqual(trace.summarize_trace(self.path, whole_graph=True), report)

    def test_ambiguous_or_missing_evidence_is_rejected(self):
        graph = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
        api = "CUPTI_ACTIVITY_KIND_RUNTIME"
        for sql in (
            f"UPDATE {graph} SET end=0 WHERE correlationId=39",
            f"UPDATE {graph} SET end=1 WHERE correlationId=39",
            f"UPDATE {graph} SET end=-102 WHERE correlationId=39",
            f"UPDATE {graph} SET start=10,end=20 WHERE correlationId=39",
            f"UPDATE {graph} SET start=NULL WHERE correlationId=39",
            f"ALTER TABLE {graph} DROP COLUMN correlationId",
            f"ALTER TABLE {api} DROP COLUMN correlationId",
            f"UPDATE {graph} SET correlationId=NULL WHERE correlationId=39",
            f"UPDATE {graph} SET correlationId=40 WHERE correlationId=39",
            f"UPDATE {graph} SET correlationId=41 WHERE correlationId=40",
            f"UPDATE {api} SET correlationId=39 WHERE correlationId=40",
            f"UPDATE {api} SET correlationId=77 WHERE correlationId=40",
            f"UPDATE {api} SET nameId=3 WHERE correlationId=40",
            f"UPDATE {api} SET correlationId=NULL WHERE correlationId=40",
            f"UPDATE {api} SET start=-1 WHERE correlationId=40",
            f"UPDATE {api} SET end=NULL WHERE correlationId=40",
            f"UPDATE {api} SET start=101 WHERE correlationId=40",
            f"INSERT INTO {api} VALUES(1,2,1,40)",
            f"INSERT INTO {api} VALUES(1,2,1,39)",
            f"DELETE FROM {api} WHERE correlationId=40",
            f"DELETE FROM {api}",
            f"DELETE FROM {graph} WHERE start >= 0",
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(-60,-50,2,4)",
        ):
            with self.subTest(sql=sql):
                # Each mutation gets its own committed snapshot for the read-only parser.
                copy = self.path.with_suffix(".mutated")
                with closing(sqlite3.connect(copy)) as db:
                    self.db.backup(db)
                    db.execute(sql)
                    db.commit()
                with self.assertRaises(ValueError):
                    trace.summarize_trace(copy, whole_graph=True)

    def test_rolling_refreshes_still_need_independent_evidence_and_counts(self):
        spec = {"engine": "rolling", "method": "returns", "group_steps": 1, "steps": 1}
        header = {"problem": {"spec": spec}}
        self.db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,graphNodeId)"
        )
        self.db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,2,0)",
            [(t, t + 1) for i in range(6) for t in range(90 + i * 200, 93 + i * 200)],
        )
        self.db.commit()
        report = trace.summarize_trace(self.path, whole_graph=True)
        checks.check_graphs(report, header, 6, "train")
        self.assertEqual(report["external"]["calls"], 18)
        self.assertEqual(report["gpu_span_ms"], 1130 / 1e6)
        self.db.executescript("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=90;")
        incomplete = trace.summarize_trace(self.path, whole_graph=True)
        with self.assertRaisesRegex(ValueError, "refresh count"):
            checks.check_graphs(incomplete, header, 6, "train")
        self.db.executescript(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(-5,-2,2,0);"
        )
        with self.assertRaisesRegex(ValueError, "pre-capture"):
            trace.summarize_trace(self.path, whole_graph=True)
