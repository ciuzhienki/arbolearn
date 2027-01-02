"""Synthetic paired blocks. No device, model, or measurements required."""

import unittest
from fractions import Fraction

if __package__:
    from . import cost
else:
    import cost


def records(cores):
    work = {
        "host": 130,
        "bridge": 110,
        "replay": 100,
        "capture": 85,
        "eager": 115,
        "queue": 120 if cores == 1 else 80,
    }
    for phase in ("warm", "time"):
        for n, stride in ((1, 4), (32, 32)):
            starts = (0, 64) if phase == "warm" else range(0, 128, stride)
            for b in (32, 128):
                for start in starts:
                    for mode, r in work.items():
                        extra = mode == "replay" and start < 64 and n == 1
                        yield {
                            "phase": phase,
                            "mode": mode,
                            "budget": b,
                            "start": start,
                            "n": n,
                            "ns": 10**12 if phase == "warm" else 100 + b * r,
                            "root_ns": 80,
                            "prepare_ns": 20,
                            "host_tail_ns": 10 * b if extra else 0,
                            "host_tail_waves": int(extra),
                            "waves": b + 1,
                            "physical": n * (b + 1),
                        }


def fixture():
    return [
        {"pair": p, "slot": s, "cores": c, "records": list(records(c))}
        for p, first in enumerate((1, 2, 2, 1, 1, 2))
        for s, c in enumerate((first, 3 - first))
    ]


def score(left, right):
    def blocks(x):
        return [[{"ns": v} for v in row] for row in x]

    return cost._contrast(1, blocks(left), blocks(right), False, True)


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = cost.tables(fixture()[::-1])

    def test_cells_and_warm_exclusion(self):
        expected = {"timing": 96, "contrasts": 208, "placement": 8, "screen": 30}
        self.assertEqual({k: len(v) for k, v in self.result.items()}, expected)
        for rows in self.result.values():
            self.assertTrue(all(list(row) == list(rows[0]) for row in rows))
        for row in self.result["timing"]:
            self.assertEqual(row["requests"], 96 if row["n"] == 1 else 12)
            if row["mode"] == "capture":
                self.assertEqual(row["mean_ns"], 100 + 85 * row["budget"])

    def test_fixed_graph_and_paired_wave_costs(self):
        for row in self.result["placement"]:
            self.assertEqual((row["gap_1_ns"], row["gap_2_ns"]), (35, -5))
            self.assertEqual(row["aligned_pairs"], 6)
            self.assertEqual(row["gap_reduction_ns"], 40)
            self.assertEqual(row["queue_saved_root_mean_ns"], 0)

    def test_complete_wave_sensitivity(self):
        rows = [
            r
            for r in self.result["screen"]
            if r["primary"]
            and (r["n"], r["left"], r["right"]) == (1, "capture", "replay")
        ]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["all_5"])
        self.assertEqual(rows[0]["pass_10_cells"], 2)
        self.assertFalse(rows[0]["all_10"])

    def test_exact_threshold_and_consistency(self):
        for t, small, large in [
            (900, True, True),
            (901, True, False),
            (950, True, False),
            (951, False, False),
        ]:
            row = score([[t]] * 6, [[1000]] * 6)
            self.assertEqual((row["pass_5"], row["pass_10"]), (small, large))
        self.assertFalse(score([[50]] * 5 + [[100]], [[100]] * 6)["direction"])

    def test_omission_counts(self):
        row = score([[89]] * 5 + [[95]], [[100]] * 6)
        self.assertTrue(row["pass_10"])
        self.assertEqual(row["omit_pass_10"], 1)
        self.assertEqual(row["omit_worst_center"], Fraction(451, 500))

    def test_paired_tail_warns_without_overruling_the_gate(self):
        row = score([[80] + [40] * 15] * 6, [[50] + [100] * 15] * 6)
        self.assertTrue(row["pass_10"] and row["tail_warning"])
        self.assertEqual(row["p95_ratio"], Fraction(4, 5))
        self.assertEqual(row["paired_p95"], Fraction(8, 5))
        self.assertEqual((row["over_5"], row["worst_penalty_ns"]), (6, 30))

    def test_broken_pairs(self):
        jobs = fixture()
        first = jobs[0]["records"]
        first[-1], first[-2] = first[-2], first[-1]
        with self.assertRaisesRegex(ValueError, "order"):
            cost.tables(jobs)
        first.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            cost.tables(jobs)


if __name__ == "__main__":
    unittest.main()
