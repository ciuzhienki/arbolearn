"""Synthetic complete grids for the paired engineering screen."""

import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from . import order, ratios
else:
    import order
    import ratios


def fixture():
    times = {"queue": 800, "capture": 1000, "eager": 1250, "host": 1200}
    valid = {
        (n, b, *pair): True
        for n, b, pair in product((1, 32), (32, 128), order.CONTRASTS)
    }
    setups, rows = [], []
    for p in range(8):
        plans = [
            {
                "n": n,
                "predict_ns": 51,
                "prepare_ns": 301,
                "capture_ns": 501 + p,
                "eager_bytes": 720 * n,
                "inference_bytes": 721 * n,
            }
            for n in (1, 32)
        ]
        setups.append(
            {
                "type": "READY",
                "roots": 256,
                "math": "winograd",
                "load_ns": 100,
                "setup_ns": 2000,
                "plans": plans,
            }
        )
        for req in order.requests(f"part{p}", ("12" * 32, "34" * 32)):
            if req.phase != "time":
                continue
            m, b, s, n = req.cell
            rows.append(
                {
                    "n": n,
                    "budget": b,
                    "mode": m,
                    "process": p,
                    "start": s,
                    "ns": times[m],
                    "root_ns": 111,
                    "prepare_ns": 222,
                    "waves": b + 1,
                    "physical": n * (b + 1),
                    "tree_bytes": None if m == "host" else n * (b + 1) * 572,
                    "workspace_bytes": None if m == "host" else n * (b + 1) * 640,
                    "host_tail_waves": 0,
                    "host_tail_ns": 0,
                }
            )
    return rows, setups, valid


def select(rows, **criteria):
    return [r for r in rows if all(r[k] == v for k, v in criteria.items())]


def one(rows, **criteria):
    (row,) = select(rows, **criteria)
    return row


class Timing(unittest.TestCase):
    def setUp(self):
        self.rows, self.setups, self.valid = fixture()

    def run_tables(self):
        return ratios.tables(self.rows, self.setups, self.valid)

    def test_accounting_and_wait_boundaries(self):
        result = self.run_tables()
        self.assertEqual(
            {k: len(v) for k, v in result.items()},
            {"timing.tsv": 16, "pairs.tsv": 96, "gates.tsv": 12},
        )
        for table in result.values():
            for row in table:
                self.assertEqual(list(row), list(table[0]))
                self.assertTrue(
                    all(
                        type(x) in (str, int, Fraction, bool, type(None))
                        for x in row.values()
                    )
                )
        for r in result["timing.tsv"]:
            n, b = r["n"], r["budget"]
            count = 1024 // n
            self.assertEqual((r["requests"], r["decisions"]), (count, 1024))
            self.assertEqual(r["calls_per_request"], b + 1)
            self.assertEqual(r["physical_per_request"], n * (b + 1))
            waits = 2 if r["mode"] == "queue" else b + 1
            self.assertEqual(
                (r["waits_per_request"], r["total_waits"]), (waits, count * waits)
            )
            self.assertEqual(
                r["root_mean_ns"] + r["prepare_mean_ns"] + r["remainder_mean_ns"],
                r["mean_ns"],
            )
            self.assertEqual(
                r["decisions_per_s"], Fraction(1024 * 10**9, r["total_ns"])
            )
            self.assertEqual(r["physical_rows_per_s"], (b + 1) * r["decisions_per_s"])
            self.assertEqual(r["visits_per_s"], b * r["decisions_per_s"])
            if r["mode"] == "host":
                self.assertIsNone(r["tree_bytes"])
                self.assertIsNone(r["plan_bytes_min"])
        self.assertTrue(all(r["both_budgets"] for r in result["gates.tsv"]))

    def test_pair_by_start_before_taking_medians_or_sums(self):
        for row in self.rows:
            start = row["start"]
            if row["n"] == 1 and row["mode"] == "queue" and start >= 192:
                row["ns"] = 9000
            if row["n"] == 1 and row["mode"] == "capture" and start >= 192:
                row["ns"] = 10000
            if row["n"] == 32 and row["mode"] == "queue":
                row["ns"] = 1800 if start == 224 else 600
        result = self.run_tables()
        for pair in select(result["pairs.tsv"], right="capture"):
            expected = Fraction(17, 20) if pair["n"] == 1 else Fraction(9, 10)
            self.assertEqual(pair["ratio"], expected)
        gate = one(result["gates.tsv"], n=1, budget=32, right="capture")
        self.assertEqual(gate["total_ratio"], Fraction(49, 55))
        batch = one(result["gates.tsv"], n=32, budget=32, right="capture")
        self.assertTrue(batch["median_ok"])
        self.assertFalse(batch["p95_ok"])
        self.assertEqual(
            self.run_tables(),
            ratios.tables(list(reversed(self.rows)), self.setups, self.valid),
        )

    def test_five_extreme_requests_escape_the_old_screen(self):
        for row in select(self.rows, mode="queue", n=1, budget=32):
            row["ns"] = 850 if row["start"] < 128 + 123 else 20000
        for row in select(self.rows, mode="host", n=1, budget=32):
            row.update(ns=2000, host_tail_ns=1000, host_tail_waves=1)
        result = self.run_tables()
        gate = one(result["gates.tsv"], n=1, budget=32, right="capture")
        self.assertTrue(gate["median_ok"] and gate["all_faster"] and gate["p95_ok"])
        self.assertEqual(gate["paired_ratio_p95"], Fraction(85, 100))
        self.assertEqual(gate["total_ratio"], Fraction(123 * 85 + 5 * 2000, 128 * 100))
        self.assertFalse(
            gate["total_median_ok"] or gate["totals_all_faster"] or gate["total_ok"]
        )
        self.assertFalse(gate["passed"])
        host = one(result["gates.tsv"], n=1, budget=32, right="host")
        self.assertTrue(host["padded_speed"])
        self.assertEqual(host["host_lower_total_ratio"], gate["total_ratio"])
        self.assertFalse(host["host_lower_speed"] or host["speed"])
        self.assertFalse(host["both_budgets"])

    def test_total_time_limits_bind_independently(self):
        # One expensive process can dominate the pooled total.
        for row in select(self.rows, n=1, process=7, budget=32):
            if row["mode"] in ("queue", "capture"):
                row["ns"] = 95000 if row["mode"] == "queue" else 100000
        # One tied process, with its excess concentrated on one request.
        one(self.rows, n=1, budget=128, mode="queue", start=128, process=7)["ns"] = (
            26400
        )
        # Five slightly expensive processes lift the median alone.
        for row in select(self.rows, n=1, mode="capture", budget=128):
            if row["process"] < 5:
                row["ns"] = 13750 if row["start"] == 128 else 1062
            else:
                row["ns"] = 812
        # Use queue/host for the tied process, retaining all host times at 1000.
        for row in select(self.rows, n=1, mode="host", budget=128):
            row["ns"] = 1000
        gates = self.run_tables()["gates.tsv"]
        for budget, right, failed in (
            (32, "capture", "total_ok"),
            (128, "host", "totals_all_faster"),
            (128, "eager", "total_median_ok"),
        ):
            gate = one(gates, n=1, budget=budget, right=right)
            self.assertTrue(gate["median_ok"] and gate["all_faster"] and gate["p95_ok"])
            keys = ("total_median_ok", "totals_all_faster", "total_ok")
            self.assertEqual([k for k in keys if not gate[k]], [failed])
            self.assertFalse(gate["speed"])

    def test_input_medians_and_paired_tail_are_diagnostics_only(self):
        for row in select(self.rows, n=32, budget=32):
            i = (row["start"] - 128) // 32
            if row["mode"] == "capture":
                row["ns"] = [2000, 1600, 1200, 1200][i]
            elif row["mode"] == "queue":
                row["ns"] = (
                    1800 if i == 2 and row["process"] < 2 else [1000, 1700, 600, 600][i]
                )
        result = self.run_tables()
        times = one(result["timing.tsv"], n=32, budget=32, mode="queue")
        self.assertEqual((times["p95_ns"], times["input_median_p95_ns"]), (1800, 1700))
        gate = one(result["gates.tsv"], n=32, budget=32, right="capture")
        self.assertEqual(gate["paired_ratio_p95"], Fraction(3, 2))
        self.assertEqual(gate["input_median_ratio_p95"], Fraction(17, 16))
        self.assertEqual(gate["p95_ratio"], Fraction(9, 10))
        self.assertTrue(gate["passed"])

    def test_nearest_rank_and_exact_thresholds_in_both_services(self):
        # One nanosecond is lost by binary64 conversion at this scale.
        unit = 10**17
        for n, tail in ((1, 52), (32, 2)):
            items = select(self.rows, n=n, budget=32, mode="queue")
            for row in select(self.rows, n=n, budget=32, mode="capture"):
                row["ns"] = 20 * unit
            for i, row in enumerate(items):
                row["ns"] = (21 if i < tail else 16) * unit

            def gate(n=n):
                return one(
                    self.run_tables()["gates.tsv"], n=n, budget=32, right="capture"
                )

            self.assertEqual(gate()["p95_ratio"], Fraction(21, 20))
            self.assertTrue(gate()["passed"])
            for row in items[:tail]:
                row["ns"] += 1
            self.assertFalse(gate()["p95_ok"])
            for row in items:
                row["ns"] = 18 * unit
            self.assertTrue(gate()["passed"])
            for row in items:
                row["ns"] += 1
            self.assertFalse(gate()["median_ok"])

    def test_one_tied_process_or_bad_decisions_veto_only_their_contrast(self):
        for row in select(self.rows, process=7, n=1, budget=32, mode="queue"):
            row["ns"] = 1000
        self.valid[32, 128, "capture", "eager"] = False
        table = self.run_tables()["gates.tsv"]
        tied = one(table, n=1, budget=32, right="capture")
        self.assertTrue(tied["median_ok"] and tied["p95_ok"])
        self.assertFalse(tied["all_faster"])
        self.assertFalse(tied["passed"])
        other = one(table, n=1, budget=128, right="capture")
        self.assertTrue(other["passed"])
        self.assertFalse(other["both_budgets"])
        invalid = one(table, n=32, budget=128, right="eager")
        self.assertTrue(invalid["speed"])
        self.assertFalse(invalid["passed"])
        self.assertTrue(one(table, n=32, budget=128, right="host")["both_budgets"])

    def test_host_tail_removed_per_request_before_both_statistics(self):
        host = select(self.rows, mode="host", budget=128)
        for r in host:
            r.update(host_tail_waves=2, host_tail_ns=400)
        result = self.run_tables()
        for n in (1, 32):
            item = one(result["timing.tsv"], n=n, budget=128, mode="host")
            self.assertEqual(item["host_tail_waves"], 2 * item["requests"])
            self.assertEqual(item["host_lower_total_waits"], 127 * item["requests"])
            self.assertEqual(item["host_lower_total_ns"], 800 * item["requests"])
            gate = one(result["gates.tsv"], n=n, budget=128, right="host")
            self.assertTrue(gate["padded_speed"])
            self.assertEqual(gate["host_lower_median_ratio"], 1)
            self.assertFalse(gate["host_lower_speed"])
            self.assertFalse(gate["speed"])
            self.assertIsNone(gate["host_lower_recovery_bound_requests"])

    def test_unequal_tail_costs_can_change_the_pooled_percentile(self):
        for r in select(self.rows, mode="host", n=1):
            tail = 500 if r["start"] < 251 else 100
            r.update(host_tail_waves=1, host_tail_ns=tail)
        result = self.run_tables()
        host = one(result["timing.tsv"], n=1, budget=32, mode="host")
        # 40 higher times out of 1024 fail to reach the nearest-rank cutoff.
        self.assertEqual(host["host_lower_p95_ns"], 700)
        gate = one(result["gates.tsv"], n=1, budget=32, right="host")
        self.assertEqual(gate["host_lower_p95_ratio"], Fraction(8, 7))
        self.assertFalse(gate["host_lower_p95_ok"])

    def test_recovery_charges_one_plan_per_process_and_shape(self):
        result = self.run_tables()
        for g in result["gates.tsv"]:
            if g["right"] == "capture":
                self.assertEqual(g["setup_bound_ns"], 0)
                self.assertEqual(g["recovery_bound_requests"], 0)
            else:
                self.assertEqual(g["capture_cost_ns"], Fraction(1009, 2))
                self.assertEqual(g["setup_bound_ns"], Fraction(1611, 2))
                if g["right"] == "eager":
                    self.assertEqual(g["mean_saved_ns"], 250)
                    self.assertEqual(g["capture_requests"], 3)
                    self.assertEqual(g["recovery_bound_requests"], 4)
                else:
                    self.assertEqual(g["recovery_bound_requests"], 3)
        for r in select(result["pairs.tsv"], right="eager"):
            self.assertEqual(r["setup_bound_ns"], 802 + r["process"])

    def test_recovery_never_rounds_a_positive_remainder_away(self):
        unit = 10**17
        for r in self.rows:
            if r["mode"] in ("capture", "eager"):
                r["ns"] = unit if r["mode"] == "capture" else 2 * unit
        for setup in self.setups:
            setup["setup_ns"] = 10 * unit
            for p in setup["plans"]:
                p.update(capture_ns=unit + 1, prepare_ns=unit)
        gates = select(self.run_tables()["gates.tsv"], right="eager")
        self.assertTrue(all(g["capture_requests"] == 2 for g in gates))
        self.assertTrue(all(g["recovery_bound_requests"] == 3 for g in gates))

    def test_malformed_measurements_and_inputs(self):
        for change in (
            {"process": 8},
            {"n": True},
            {"start": 129},
            {"budget": 31},
            {"mode": "other"},
            {"ns": 100},
            {"root_ns": 0.1},
            {"waves": 1},
            {"physical": 0},
            {"tree_bytes": None},
            {"host_tail_ns": 10, "host_tail_waves": 1},
            {"audit": True},
            {"phase": "warm"},
            {"ns": 333},
        ):
            i = next(
                i
                for i, r in enumerate(self.rows)
                if r["mode"] == "queue" and r["n"] == 32
            )
            with self.subTest(change=change), self.assertRaises(ValueError):
                ratios.tables(
                    [self.rows[i] | change, *self.rows[:i], *self.rows[i + 1 :]],
                    self.setups,
                    self.valid,
                )
        for broken in (self.rows[:-1], self.rows + [self.rows[0]]):
            with self.assertRaises(ValueError):
                ratios.tables(broken, self.setups, self.valid)
        with self.assertRaises(ValueError):
            ratios.tables(self.rows, self.setups[:-1], self.valid)
        with self.assertRaises(ValueError):
            ratios.tables(self.rows, self.setups, {})
        self.setups[1]["plans"].reverse()
        with self.assertRaises(ValueError):
            self.run_tables()


if __name__ == "__main__":
    unittest.main()
