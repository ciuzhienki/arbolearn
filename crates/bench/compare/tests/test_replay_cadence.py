"""Ensure replay comparisons cannot silently lose failures or change work."""

import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import replay_cadence as cadence


def inputs():
    return [
        {
            "panel": "test",
            "task": "lake",
            "collection": stream,
            "seed": seed,
            "schedule": name,
            "rows": 12,
            "allowance": 12,
            "capacity": 8,
            "max_batch": 4,
            "warmup": 4,
            "every": 4,
            "per_trigger": 1,
            "batch": 4,
            "updates": 3,
            "draws": 12,
            "unused": 0,
            "positive": 0,
            "reward_sum": 0,
            "half_return": 1,
            "final_return": 0,
        }
        for stream in cadence.STREAMS
        for seed in range(100, 164)
        for name in sorted(cadence.SCHEDULES)
    ]


class ReplayCadence(unittest.TestCase):
    def setUp(self):
        config = patch.multiple(cadence, PANELS={"test": 100}, TASKS=("lake",))
        config.start()
        self.addCleanup(config.stop)

    def test_pairs_by_seed_and_keeps_all_losses(self):
        rows = inputs()
        for r in rows:
            if r["schedule"] == "Paced":
                r["final_return"] = {100: -2, 102: 1, 104: -1, 105: 1e-12}.get(
                    r["seed"], 0
                )
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))
        data.seek(0)
        out = io.StringIO()
        cadence.report(data, out)
        results = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(results), 6)
        first = results[0]
        self.assertEqual(first["second"], "Held")
        self.assertEqual((first["wins"], first["losses"]), ("1", "2"))
        self.assertEqual(first["worst_seed"], "100")
        self.assertEqual(first["loss_seeds"], "100 104")
        self.assertAlmostEqual(float(first["final_return_delta"]), -2 / 64)
        self.assertEqual(results[1]["worst_seed"], "")

    def test_rejects_missing_pair_seed_or_stream_and_duplicate(self):
        rows = inputs()
        for bad in (rows[:-1], rows[4:], rows[:256], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                cadence.group(bad)

    def test_checks_prefix_cost_scores_and_sampling_plan(self):
        for change, reason in (
            ({"warmup": 3}, "over budget before"),
            ({"draws": 11}, "update count"),
            ({"unused": 1}, "allowance mismatch"),
            ({"half_return": "nan"}, "nonfinite"),
            ({"positive": 1}, "coverage stream"),
            ({"capacity": 9}, "limits differ"),
            ({"batch": 3, "draws": 9, "unused": 3}, "schedule changed"),
        ):
            rows = inputs()
            rows[0].update(change)
            with self.assertRaisesRegex(ValueError, reason):
                cadence.group(rows)

    def test_only_cross_schedule_pair_can_change_work(self):
        rows = inputs()
        for name in ("Paced", "Held"):
            for row in rows:
                if row["schedule"] == name:
                    row.update(batch=3, draws=9, unused=3)
            if name == "Paced":
                with self.assertRaisesRegex(ValueError, "release different work"):
                    cadence.group(rows)
        self.assertEqual(len(cadence.group(rows)), 2)

    def test_crossed_changes_are_checked_against_ordinary_fits(self):
        ref = {
            "Held": {"final_return": 1, "final_policy": "1x"},
            "Paced": {"final_return": 0, "final_policy": "0x"},
        }
        r = {
            "baseline": "Held",
            "candidate": "Paced",
            "collection": "Online",
            "base_on_base": 1,
            "cand_on_base": 1,
            "base_on_cand": 1,
            "cand_on_cand": 0,
            "change": -1,
            "drain": -0.5,
            "stream": -0.5,
            "interaction": -1,
            "residual": 0,
            "state": "0",
            "before": "1",
            "after": "0",
            "visits": "100",
            "contribution": "-1",
            "revert_gain": "0",
        }
        cadence.check_effect(r, ref)
        for k, v in (
            ("cand_on_cand", 1),
            ("collection", "Coverage"),
            ("cand_on_base", 0),
            ("interaction", 0),
            ("residual", -1),
            ("contribution", "1"),
            ("visits", "nan"),
            ("after", "2"),
            ("state", ""),
            ("revert_gain", "inf"),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                cadence.check_effect({**r, k: v}, ref)

    def test_crossover_also_requires_complete_matched_panels(self):
        groups = cadence.group(inputs())
        rows = [
            dict(
                panel=key[0],
                task=key[1],
                collection=key[2],
                seed=seed,
                baseline=a,
                candidate=b,
                residual=0,
                **dict.fromkeys((*cadence.OUTCOMES, *cadence.EFFECTS), "0"),
                **dict.fromkeys(cadence.ACTION, ""),
            )
            for key, seeds in groups.items()
            for seed in seeds
            for b, a in cadence.PAIRS[:2]
        ]

        def table(values):
            text = io.StringIO()
            writer = csv.DictWriter(text, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(values)
            text.seek(0)
            return cadence.crossed(groups, text)

        self.assertEqual(len(table(rows)), 4)
        for bad in (rows[1:], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                table(bad)
