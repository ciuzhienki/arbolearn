"""Exercise the archived quantiles, process order, and numerical checks offline."""

import unittest
from copy import deepcopy

import shapes
from shape_rows import first, load, quantiles


class Shapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.rows = load(shapes.DEFAULT)

    def test_observed_panel(self):
        shapes.verify(self.meta, self.rows)
        self.assertEqual(len(self.rows["processes"]), 216)
        self.assertTrue(
            all(
                float(r["family_high"]) < 1 and r["status"] == "within"
                for r in self.rows["evidence"]
            )
        )
        self.assertEqual("".join(first(i)[0] for i in range(12)), "rjrjrjjrjrjr")

    def test_even_pool_and_nearest_rank(self):
        self.assertEqual(quantiles(range(20, 0, -1)), {"median": 10.5, "p95": 19})
        self.assertEqual(quantiles(range(1, 52)), {"median": 26, "p95": 49})

    def test_process_and_summary_disagree(self):
        for table, field, bad in (
            ("processes", "first", "jax"),
            ("processes", "setup_ns", "0"),
            ("processes", "train_after", "1250"),
            ("processes", "train_median_ns", "1"),
            ("processes", "infer_omit_p95_ns", "1"),
            ("processes", "peak_mib", "8192"),
            ("processes", "train_wait", "1.1"),
            ("checks", "train_online", "0.5"),
            ("checks", "train_retained_loss", "1"),
            ("checks", "train_jax_repeat_loss", "0.01"),
            ("checks", "rust_ready_ns", "1"),
            ("checks", "train_rust_median_ns", "1"),
            ("checks", "infer_jax_start", "-90"),
            ("evidence", "family_high", "0.999999"),
        ):
            with self.subTest(table=table, field=field):
                changed = deepcopy(self.rows)
                changed[table][0][field] = bad
                with self.assertRaises(ValueError):
                    shapes.verify(self.meta, changed)

    def test_wrong_scope_and_incomplete_panel(self):
        for key, value in (
            ("timing_scope", "within_process"),
            ("check_trace", False),
            ("precondition_with_training", False),
            ("gates", {"timing": True, "policy": True}),
        ):
            meta = deepcopy(self.meta)
            meta["header"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                shapes.verify(meta, self.rows)
        for table in self.rows:
            changed = deepcopy(self.rows)
            changed[table].pop()
            with self.subTest(table=table), self.assertRaises(ValueError):
                shapes.verify(self.meta, changed)


if __name__ == "__main__":
    unittest.main()
