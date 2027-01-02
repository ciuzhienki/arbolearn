"""Synthetic checks of archived timing and decision identities."""

import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from .burn_tables import (
    balanced,
    check_blocks,
    check_table,
    cross_check,
    precision,
    recorded_paths,
    startup,
    table,
)


class Paired(unittest.TestCase):
    def test_co_located_inputs_are_not_measurements(self):
        first = {
            "id": "burn-control",
            "files": [{"path": "docs/performance/burn/cpu.csv"}],
        }
        second = {
            "id": "test-data",
            "files": [{"path": "docs/performance/burn/control.csv"}],
        }
        self.assertEqual(recorded_paths({"groups": [first, second]}), [Path("cpu.csv")])
        with self.assertRaisesRegex(ValueError, "table list"):
            recorded_paths({"groups": [first, first]})

    def test_summary_uses_both_measured_operations_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "pairs.csv").write_text(
                "task,pair,first,r_train_median_ns,r_train_p95_ns,j_train_median_ns,j_train_p95_ns,r_infer_median_ns,r_infer_p95_ns,j_infer_median_ns,j_infer_p95_ns\n"
                "x,1,r,2,3,1,4,2,3,4,6\n"
                "x,2,j,3,6,3,8,1,6,2,12\n"
            )
            summary = root / "summary.csv"
            header = "task,op,blocks,median_ratio,p95_ratio\n"
            train = "x,train,2,1.5,0.75\n"
            infer = "x,infer,2,0.5,0.5\n"
            counts = Counter()
            args = (root, counts, ".", "summary", ["pairs"], ("r", "j"), None)
            summary.write_text(header + train + infer)
            with redirect_stdout(io.StringIO()) as output:
                cross_check(*args)
            self.assertIn("x 2 training ratio 1.5", output.getvalue())
            self.assertEqual(counts["independent ratios"], 4)
            for rows in (infer, infer + infer, infer + train.replace("1.5", "1.4")):
                summary.write_text(header + rows)
                with self.assertRaises(ValueError):
                    cross_check(*args)

    def test_median_of_ratios_and_order(self):
        raw = "1/1 2/1 100/100 200/100"
        check_blocks(raw, "ABBA", 1.5, {"A": 1.5, "B": 1.5})
        with self.assertRaisesRegex(ValueError, "ratio"):
            check_blocks(raw, "ABBA", 51 / 50.5)
        with self.assertRaisesRegex(ValueError, "ratio"):
            check_blocks(raw, "AABB", 1.5, {"A": 1, "B": 2})
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            check_blocks(raw, "ABBB", 1.5)
        for token in ("0", "-1", "NaN", "Inf"):
            with self.assertRaisesRegex(ValueError, "nonpositive"):
                check_blocks(f"1/1 2/{token}", "AB", 1)

    def test_percentile_by_block(self):
        row = {
            "first": "AB",
            "median_pairs_ns": "2/1 3/3",
            "median_ratio": "1.5",
            "p95_pairs_ns": "1/2 9/6",
            "p95_ratio": "1",
        }
        with self.assertRaisesRegex(ValueError, "below median"):
            check_table([row], Counter())
        row.update(p95_pairs_ns="4/2 9/6", p95_ratio="1.75")
        counts = Counter()
        check_table([row], counts)
        self.assertEqual(counts["paired medians"], 2)
        with self.assertRaises(ValueError):
            check_table([{"median_ns": "1/1", "p95_ns": "2/2"}], Counter())

    def test_missing_or_extra_rows(self):
        rows = [
            {"trial": "x", "first": first, "pair": str(i)}
            for i, first in enumerate("AB", 1)
        ]
        self.assertEqual(len(list(balanced(rows, ["trial"]))), 1)
        with self.assertRaisesRegex(ValueError, "pair IDs"):
            list(balanced(rows * 2, ["trial"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            for contents in ("a,a\n1,2\n", "a,b\n1\n", "a,b\n", "a\n1,2\n"):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    table(path)

    def test_missing_pairs_are_permitted_only_for_absent_pilot_arms(self):
        row = {"phase": "pilot", "write_median_ns": "", "write_p95_ns": ""}
        check_table([row], Counter())
        with self.assertRaisesRegex(ValueError, "missing percentile"):
            check_table([dict(row, phase="four")], Counter())
        with self.assertRaisesRegex(ValueError, "pilot"):
            check_table([dict(row, write_p95_ns="9")], Counter())

    def test_first_fit_counts_towards_recovery(self):
        row = {
            "rust_setup_ns": "70",
            "rust_first_ns": "20",
            "rust_ready_ns": "90",
            "peer_setup_ns": "95",
            "peer_first_ns": "6",
            "peer_ready_ns": "101",
            "rust_warm_median_ns": "8",
            "peer_warm_median_ns": "5",
            "break_even_fit": "5",
        }
        self.assertTrue(startup(row))
        # Only 1 `ns` apart. A float subtraction would report a tie here.
        single = dict(
            row,
            peer_warm_median_ns="9.007199254740992e+15",
            rust_warm_median_ns="9007199254740993",
            break_even_fit="12",
        )
        self.assertTrue(startup(single))
        with self.assertRaisesRegex(ValueError, "recover"):
            startup(dict(row, break_even_fit="4"))
        self.assertFalse(startup(dict(row, peer_warm_median_ns="8", break_even_fit="")))
        with self.assertRaisesRegex(ValueError, "startup time"):
            startup(dict(row, rust_setup_ns="71"))

    def test_changes_matched_by_workload(self):
        row = {"trial": "z", "task": "lake", "method": "dqn", "seed": "4"}
        summary = [dict(row, changed_states="1")]
        changes = [dict(row, old="3", new="1", state="2")]
        self.assertEqual(precision(summary, changes), 1)
        self.assertEqual(precision([dict(row, changed_states="0")], []), 0)
        with self.assertRaisesRegex(ValueError, "duplicate quality"):
            precision(summary * 2, changes * 2)
        with self.assertRaisesRegex(ValueError, "duplicate state"):
            precision([dict(row, changed_states="2")], changes * 2)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            precision(summary, [dict(changes[0], task="cliff")])
        with self.assertRaisesRegex(ValueError, "unchanged"):
            precision(summary, [dict(changes[0], new="3")])


if __name__ == "__main__":
    unittest.main()
