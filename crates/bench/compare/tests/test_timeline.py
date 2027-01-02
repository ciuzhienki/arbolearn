"""Exercise CUDA activity accounting using only temporary SQLite exports."""

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

import timeline


class Timeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "node.sqlite"
        self.sql("""
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES
              (1,'step_kernel_abcdef12'),(2,'reduce_kernel_in_f32'),(3,'kernel'),
              (4,'void internal::gemvx::kernel<float>'),(5,'input_reduce_fusion'),
              (6,'custom_op'),(7,'/private/path');
        """)

    def sql(self, script):
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(script)

    def test_repeated_nodes_cross_submissions_and_transfers(self):
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
              start,end,streamId,correlationId,graphNodeId,shortName,demangledName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (18,23,1,908172,101,3,4),(0,5,1,908171,101,1,NULL),
              (25,29,1,908172,102,5,NULL),(8,13,1,908171,102,2,NULL),
              (33,38,2,908173,NULL,6,NULL);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
              start,end,streamId,correlationId,copyKind);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (14,17,2,90,2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(
              start,end,streamId,correlationId,graphNodeId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (3,6,1,908171,103);
        """)
        with redirect_stdout(io.StringIO()) as output:
            timeline.main(["--sqlite", str(self.path)])
        raw = output.getvalue()
        for private in (str(self.path), "908171", "abcdef12", "<float>"):
            self.assertNotIn(private, raw)
        report = json.loads(raw)
        self.assertEqual(report["graph_kernel_calls"], 4)
        self.assertEqual(report["graph_submissions"], 2)
        for scope, total, busy, within, between, other in (
            ("kernels", 24, 24, 5, 5, 4),
            ("gpu", 30, 28, 4, 0, 6),
        ):
            view = report[scope]
            gaps = view["gaps"]
            self.assertEqual(view["event_ns"], total)
            self.assertEqual(view["busy_ns"], busy)
            self.assertEqual(view["overlap_ns"], total - busy)
            self.assertEqual(view["idle_ns"], 38 - busy)
            self.assertEqual(gaps["within_graph"]["ns"], within)
            self.assertEqual(gaps["between_submissions"]["ns"], between)
            self.assertEqual(gaps["other"]["ns"], other)
        for key in ("families", "symbols"):
            self.assertEqual(sum(r["ns"] for r in report[key].values()), 24)
            self.assertEqual(sum(r["calls"] for r in report[key].values()), 5)
        self.assertEqual(report["events"]["dtoh"], {"calls": 1, "ns": 3})
        for family, ns in (
            ("gemm_gemv", 5),
            ("adam", 5),
            ("reduction", 5),
            ("fused_reduction", 4),
            ("unclassified", 5),
        ):
            self.assertEqual(report["families"][family]["ns"], ns)

    def test_template_return_types_and_arguments_do_not_name_the_kernel(self):
        self.sql("""
            INSERT INTO StringIds VALUES
              (8,'std::enable_if<!T7, void>::type internal::gemvx::kernel<int,
                  (bool)0, Params<Vector<float>>>(T13)'),
              (9,'typename std::enable_if<trait<gemv<int>>, void>::type
                  other::kernel<float>(gemm<int>)'),
              (10,'void /private/path::kernel<float>()');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,demangledName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (0,3,3,4),(3,8,3,8),(8,12,3,9),(12,13,3,10);
        """)
        report = timeline.summarize(self.path)
        self.assertEqual(report["families"]["gemm_gemv"], {"calls": 2, "ns": 8})
        self.assertEqual(report["families"]["unclassified"], {"calls": 2, "ns": 5})
        self.assertEqual(
            set(report["symbols"]),
            {"internal::gemvx::kernel", "other::kernel", "unclassified"},
        )

    def test_ties_and_missing_links_never_assign_a_gap_to_one_graph(self):
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
              start,end,streamId,correlationId,graphNodeId,shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (0,6,0,1,11,1),(1,6,0,1,12,1),(8,9,0,1,13,1),
              (11,14,0,1,14,1),(11,13,0,1,15,1),(15,16,0,NULL,16,1),
              (19,21,0,0,17,1);
        """)
        report = timeline.summarize(self.path)
        self.assertIsNone(report["graph_submissions"])
        self.assertEqual(report["gpu"]["gaps"]["other"]["ns"], 8)
        self.assertEqual(report["gpu"]["gaps"]["within_graph"]["calls"], 0)
        self.assertEqual(report["families"]["unclassified"]["calls"], 0)

    def test_older_exports_keep_timings_without_inventing_graph_metadata(self):
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,7),(5,8,2);
        """)
        report = timeline.summarize(self.path)
        self.assertIsNone(report["graph_submissions"])
        self.assertIsNone(report["graph_kernel_calls"])
        self.assertEqual(report["gpu"]["gaps"]["other"]["max_ns"], 4)
        self.assertNotIn("/private", json.dumps(report))

    def test_whole_graph_envelopes_have_no_kernel_or_busy_times(self):
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start,end);
            INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (2,17),(26,43);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,copyKind);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (18,20,2),(44,46,2);
        """)
        report = timeline.summarize(self.path)
        self.assertEqual(report["span_ns"], 44)
        self.assertEqual(report["graphs"]["event_ns"], 32)
        self.assertEqual(report["graphs"]["between_graphs_ns"], 9)
        self.assertEqual(report["events"]["dtoh"]["calls"], 2)
        for field in ("gpu", "families", "kernels", "symbols"):
            self.assertNotIn(field, report)
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2,8,1);
        """)
        with self.assertRaisesRegex(ValueError, "mixed"):
            timeline.summarize(self.path)

    def test_invalid_inputs_fail_before_reporting_totals(self):
        self.sql(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,shortName);"
        )
        for values, reason in (
            ("(3,4,0,1),(6,8,1,1)", "single GPU"),
            ("(3,4,0,99)", "missing kernel"),
            ("(9,2,0,1)", "invalid GPU"),
            ("(1,1,0,1)", "nonempty"),
        ):
            self.sql(f"""
                DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL;
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES {values};
            """)
            with (
                self.subTest(values=values),
                self.assertRaisesRegex(ValueError, reason),
            ):
                timeline.summarize(self.path)
