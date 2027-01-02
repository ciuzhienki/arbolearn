"""Synthetic timing blocks for the paired affinity screen."""

import unittest
from fractions import Fraction

if __package__:
    from . import contrasts
else:
    import contrasts


BASE = {"queue": 200, "capture": 100, "eager": 150, "host": 130}


def fixture():
    processes = []
    for p, first in enumerate((1, 2, 2, 1, 2, 1, 1, 2)):
        for slot, cores in enumerate((first, 3 - first)):
            rows = [{"phase": "warm", "ns": 10**12}]
            for n, stride in ((1, 16), (32, 32)):
                for budget in (32, 128):
                    for start in range(128, 256, stride):
                        for j in (0, 1, 3, 2):
                            mode = tuple(BASE)[(j + p) % 4]
                            wave = 150 if cores == 2 and mode == "queue" else BASE[mode]
                            rows.append(
                                {
                                    "phase": "time",
                                    "mode": mode,
                                    "n": n,
                                    "budget": budget,
                                    "start": start,
                                    "ns": 20 + budget * wave,
                                    "root_ns": 15,
                                    "prepare_ns": 5,
                                    "host_tail_ns": 0,
                                }
                            )
            processes.append({"pair": p, "slot": slot, "cores": cores, "records": rows})
    return processes


def change_dual(processes, cost):
    for proc in processes:
        if proc["cores"] == 2:
            for r in proc["records"][1:]:
                r["ns"] = 20 + r["budget"] * cost(proc["pair"], r)


class Affinity(unittest.TestCase):
    def test_half_gap_counts_each_wave_once(self):
        result = contrasts.tables(fixture()[::-1])
        self.assertEqual(
            {k: len(v) for k, v in result.items()},
            {"timing": 32, "pairs": 32, "strata": 24, "mechanism": 4, "gates": 32},
        )
        for rows in result.values():
            self.assertTrue(all(list(x) == list(rows[0]) for x in rows))
        for row in result["mechanism"]:
            self.assertEqual((row["d1_ns"], row["d2_ns"]), (100, 50))
            self.assertEqual(row["queue_wave_ratio"], Fraction(3, 4))
            self.assertTrue(row["passed"] and row["both_budgets"])

    def test_slower_capture_cannot_supply_the_required_savings(self):
        jobs = fixture()
        change_dual(
            jobs,
            lambda p, r: {"queue": 170, "capture": 130}.get(r["mode"], BASE[r["mode"]]),
        )
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertEqual(row["pairs_narrowed"], 0)
            self.assertFalse(row["fixed_capture_ok"] or row["passed"])

    def test_equal_proportional_gains(self):
        jobs = fixture()
        change_dual(jobs, lambda p, r: BASE[r["mode"]] // 2)
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertEqual(row["pattern"], "broad")
            self.assertFalse(row["passed"])

    def test_broad_and_disproportionate_can_coexist(self):
        jobs = fixture()
        cost = {**BASE, "queue": 71, "capture": 60, "eager": 80}
        change_dual(jobs, lambda _p, r: cost[r["mode"]])
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertTrue(row["passed"] and row["broad"])
            self.assertEqual(row["pattern"], "disproportionate")

    def test_one_fast_pair_cannot_carry_seven_negligible_gains(self):
        jobs = fixture()
        for proc in jobs:
            single = proc["cores"] == 1
            for row in proc["records"][1:]:
                rate = 980
                if row["mode"] == "queue":
                    if proc["pair"] < 7:
                        rate = 1000 if single else 989
                    else:
                        rate = 3000 if single else 1500
                row["ns"] = 20 + row["budget"] * rate
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertEqual(row["pairs_narrowed"], 8)
            self.assertLess(row["queue_wave_ratio"], Fraction(9, 10))
            self.assertFalse(row["passed"])

    def test_seven_pairs_and_both_budgets(self):
        jobs = fixture()

        def cost(p, r):
            if r["mode"] != "queue":
                return BASE[r["mode"]]
            limit = 6 if r["n"] == 1 and r["budget"] == 128 else 7
            return 149 if p < limit else 151

        change_dual(jobs, cost)
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertEqual(row["passed"], row["pairs_narrowed"] == 7)
            self.assertEqual(row["both_budgets"], row["n"] == 32)

    def test_reversal_in_a_stratum(self):
        jobs = fixture()
        change_dual(
            jobs,
            lambda p, r: (
                (500 if p == 0 else 100) if r["mode"] == "queue" else BASE[r["mode"]]
            ),
        )
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertEqual(row["pairs_narrowed"], 7)
            self.assertFalse(row["aligned"] or row["passed"])

    def test_host_sensitivity_can_veto_a_speed_result(self):
        jobs = fixture()
        for proc in jobs:
            for r in proc["records"][1:]:
                if r["mode"] == "host":
                    r["host_tail_ns"] = 25 * r["budget"]
        for row in contrasts.tables(jobs)["gates"]:
            if (row["left"], row["right"]) == ("capture", "host"):
                self.assertTrue(row["speed"])
                self.assertFalse(row["host_lower_speed"] or row["passed"])

    def test_slow_comparator_cannot_support_a_specific_effect(self):
        jobs = fixture()
        cost = {**BASE, "queue": 135, "capture": 120}
        change_dual(jobs, lambda _p, r: cost[r["mode"]])
        for row in contrasts.tables(jobs)["mechanism"]:
            self.assertTrue(row["fixed_capture_ok"])
            self.assertEqual(row["pairs_narrowed"], 8)
            self.assertFalse(row["passed"])

    def test_mismatched_pair(self):
        jobs = fixture()
        jobs[0]["records"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            contrasts.tables(jobs)


if __name__ == "__main__":
    unittest.main()
