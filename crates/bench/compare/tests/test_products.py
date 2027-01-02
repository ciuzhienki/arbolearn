"""Require one complete, ordered device read per matrix product."""

import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

import products


class ProductWindows(unittest.TestCase):
    def test_require_a_matching_product_across_the_whole_sweep(self):
        case = {"m": 7, "k": 19, "n": 11, "left_t": True, "right_t": False}
        row = case | {"kernels": ["sgemm_nt", "splitKreduce"]}
        products.check_provider([row], "SGEMM")
        products.check_provider(
            [row, case | {"kernels": ["gemv2T_kernel_val"]}], "gemm,sgemm,gemv"
        )
        for invalid in ("", "sgemm,", ",gemv", "sgemm, ,gemv"):
            with self.assertRaisesRegex(ValueError, "empty product symbol"):
                products.check_provider([row], invalid)
        for names in [[], ["matmul_entry"], ["sgemm_tt", "sgemm_nt"]]:
            with self.assertRaisesRegex(ValueError, "transposed"):
                products.check_provider([row, case | {"kernels": names}], "sgemm")

    def test_namespace_matters_for_a_generic_cuda_kernel(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES
                    (1,'kernel'),(2,'internal::gemvx::kernel<float>'),
                    (3,'gemmSN_NN_kernel'),(4,'void gemmSN_NN_kernel<float>');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,demangledName);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,1,2),(2,3,3,4),(4,5,1,0);
            """)
            events = list(products.kernel_events(db))
            self.assertEqual(
                [e[-1] for e in events],
                ["internal::gemvx::kernel<float>", "gemmSN_NN_kernel", "kernel"],
            )
            db.execute(
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=99 WHERE start=2"
            )
            with self.assertRaisesRegex(ValueError, "unnamed kernel"):
                list(products.kernel_events(db))

    def test_reduced_precision_is_visible_even_after_exact_integer_checks(self):
        row = {"m": 1, "k": 7, "n": 11}
        products.record_precision([row], [6145], require_exact=False)
        self.assertEqual(row["probe_ulp"], 6145)
        with self.assertRaisesRegex(ValueError, "6145 ULP"):
            products.record_precision([row], [6145], require_exact=True)
        products.record_precision([row], [0], require_exact=True)
        self.assertEqual(row["probe_ulp"], 0)
        for errors in ([], [0, 0], [True], [-1], [0x100000000]):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                products.record_precision([row], errors, require_exact=False)

    def test_clock_samples_exclude_setup_teardown_and_partial_reads(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end)")
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?)",
                [(5, 8), (12, 20005)],
            )
            self.assertIsNone(products.kernel_clocks(db, []))
            db.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME(utcEpochNs)")
            db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (100)")
            self.assertIsNone(products.kernel_clocks(db, None))
            samples = [
                (80, 99, 600),
                (101, 106, 750),
                (105, 10105, 1500),
                (20104, 20106, 750),
            ]
            self.assertEqual(
                products.kernel_clocks(db, samples), [{"sm_mhz": 1500, "ms": 0.01}]
            )
            self.assertEqual(products.kernel_clocks(db, []), [])
            db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (1000)")
            self.assertIsNone(products.kernel_clocks(db, samples))

    def test_repack_and_multiply_are_one_sample(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (0,'repack'), (1,'matmul');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, streamId, shortName);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (2,6,4,0), (7,17,4,1), (22,29,4,1),
                    (32,37,4,1), (46,58,4,0), (59,73,4,1);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
                    start, end, bytes, streamId, copyKind);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                    (18,21,24,4,2), (29,32,48,4,2), (37,42,48,4,2), (74,77,24,4,2);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start);
            """)
            shapes = [{"m": 2, "n": 3}, {"m": 3, "n": 4}]
            walls = [20, 12, 10, 37]
            one, two = products.measurements(db, shapes, 2, wall_ns=walls)
            self.assertEqual(one["kernel_ns"], [14, 26])
            self.assertEqual(two["kernel_ns"], [7, 5])
            self.assertEqual(one["launches"], [2, 2])
            self.assertEqual(two["launches"], [1, 1])
            self.assertEqual(one["wall_ns"], [20, 37])
            self.assertEqual(two["wall_ns"], [12, 10])
            self.assertEqual(one["kernels"], ["repack", "matmul"])
            self.assertEqual(two["kernels"], ["matmul"])
            for bad in (walls[:-1], [4, *walls[1:]], [*walls, 2]):
                with self.assertRaises(ValueError):
                    products.measurements(db, shapes, 2, wall_ns=bad)
            for count in (1, 3):
                with self.assertRaises(ValueError):
                    products.measurements(db, shapes, count, wall_ns=walls)
            for update in (
                "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=2",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=8 WHERE start=2",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=3 WHERE start=7",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=5 WHERE start=7",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=0 WHERE start=7",
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0,1,4,4,8)",
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (0)",
                "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=12 WHERE start=18",
                "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=22",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=20 WHERE start=7",
            ):
                with self.subTest(update=update):
                    db.execute(update)
                    with self.assertRaises(ValueError):
                        products.measurements(db, shapes, 2, wall_ns=walls)
                    db.rollback()
