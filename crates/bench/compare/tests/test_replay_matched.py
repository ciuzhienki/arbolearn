"""Keep the replay calibration panel separate from the paired evaluation."""

import csv
import io
import sys
import unittest
from pathlib import Path
from statistics import stdev
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import replay_matched as matched

SUCCESS = "22100x1x001xx02x"
POLICIES = {
    "dry": ("00000x0x000xx00x", 0),
    "ice": ("03230x1x310xx22x", 0.563512279236426),
    "slippery": (
        "3232011310313303001131012000000000013xxxxxxxxxxx",
        -97.70017606858626,
    ),
    "inventory": ("3200000000000", 48.96657175326308),
}


def inputs(panel):
    rows = []
    for index, task in enumerate(matched.TASKS):
        policy, score = POLICIES[task]
        widths = matched.WIDTHS[task]
        # Four seed offsets sum to zero. Use different means for every task,
        # the fresh panel, the coverage stream and the two-factor arm.
        epsilon, alpha = (9 + index) / 64, (5 + index) / 64
        for stream in matched.STREAMS:
            online = stream == "Online"
            for i in range(4):
                shift = (2 * i - 3) / 1024 + (panel == "matched") / 128
                for name in matched.VARIANTS[panel]:
                    e = epsilon if name == "MatchedExplore" else 0.15
                    a = alpha if name == "MatchedRate" else 0.2
                    if name in ("Explore", "Both"):
                        e = epsilon + shift - (name == "Both") / 128
                    if name in ("Rate", "Both"):
                        a = alpha + shift + (name == "Both") / 128 if online else 0.11
                    row = {
                        "task": task,
                        "collection": stream,
                        "seed": matched.STARTS[panel] + i,
                        "variant": name,
                        "rows": 4096,
                        "draws": 8192,
                        "updates": 512,
                        "states": sum(map(bool, widths)),
                        "pairs": sum(widths),
                        "legal_pairs": sum(widths),
                        "first_positive": "" if task == "slippery" else 10,
                        "positive": 0 if task == "slippery" else 93,
                        "reward_sum": -4096 if task == "slippery" else 93,
                        "mean_epsilon": e if online else "",
                        "mean_probability": 0.5 if online else "",
                        "mean_alpha": a,
                        "half_return": score,
                        "final_return": score,
                        "half_policy": policy,
                        "final_policy": policy,
                    }
                    if panel == "matched":
                        row.update(reference_epsilon=epsilon, reference_alpha=alpha)
                    rows.append(row)
    return rows


def source(rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(reversed(rows))
    data.seek(0)
    return data


def analyze(counts, fresh=None):
    out = io.StringIO()
    matched.report(source(counts), out, source(fresh) if fresh else None)
    out.seek(0)
    return list(csv.DictReader(out))


class ReplayMatched(unittest.TestCase):
    def setUp(self):
        config = patch.multiple(matched, SEEDS=4, TASKS=("dry",))
        config.start()
        self.addCleanup(config.stop)

    def test_two_panels_and_per_task_references(self):
        with patch.object(matched, "TASKS", tuple(POLICIES)):
            results = analyze(inputs("counts"), inputs("matched"))
        self.assertEqual(len(results), 60)
        for r in results:
            i = list(POLICIES).index(r["task"])
            self.assertEqual(float(r["reference_epsilon"]), (9 + i) / 64)
            self.assertEqual(float(r["reference_alpha"]), (5 + i) / 64)
            self.assertEqual(r["start"], "83000" if r["panel"] == "counts" else "83100")
            if r["collection"] == "Coverage":
                self.assertEqual(r["mean_epsilon_first"], "")
                self.assertNotIn("Explore", r["second"])
            if r["second"] == "MatchedExplore":
                self.assertEqual(float(r["mean_epsilon_second"]), (9 + i) / 64)
                self.assertNotEqual(r["mean_epsilon_first"], r["mean_epsilon_second"])

    def test_pairs_and_interactions_use_seed_differences(self):
        rows = inputs("counts")
        for row in rows:
            if row["collection"] != "Online":
                continue
            seed, name = row["seed"], row["variant"]
            if (
                (name == "Fixed" and seed in (83001, 83002))
                or (name == "Both" and seed == 83000)
                or (name == "Explore" and seed == 83003)
            ):
                row.update(final_policy=SUCCESS, final_return=1)
            if name == "Both" and seed == 83003:
                row.update(positive=43, reward_sum=43)
        results = analyze(rows)
        self.assertEqual(len(results), 6)
        r = next(r for r in results if r["final_return_interaction"])
        self.assertEqual((r["wins"], r["losses"]), ("1", "2"))
        self.assertEqual(r["loss_seeds"], "83001 83002")
        self.assertEqual(r["worst_seed"], "83001")
        self.assertEqual(r["worst_reward_seed"], "83003")
        self.assertEqual(float(r["worst_reward_delta"]), -50)
        self.assertEqual(float(r["final_return_delta"]), -0.25)
        self.assertAlmostEqual(float(r["final_return_se"]), stdev([1, -1, -1, 0]) / 2)
        self.assertEqual(float(r["final_return_interaction"]), 0.5)
        self.assertAlmostEqual(float(r["final_return_interaction_se"]), 0.5)

    def test_exact_manifest_and_schema(self):
        rows = inputs("counts")
        for invalid in (rows[:-1], rows[4:], rows[:16], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                analyze(invalid)
        text = source(rows).read()
        for invalid in (
            text.replace("seed,variant", "variant,seed"),
            text.replace("states,pairs", "pairs,pairs"),
            text.replace("dry,Online", "dry,Online,"),
            text.replace("dry,Online", "dry"),
        ):
            with self.assertRaises(ValueError):
                matched.group(io.StringIO(invalid), "counts")
        with self.assertRaises(ValueError):
            matched.group(source(inputs("matched")), "matched")

    def test_rejects_invalid_values(self):
        for name, value in (
            ("seed", "83003.0"),
            ("seed", 83100),
            ("variant", "MatchedRate"),
            ("collection", "offline"),
            ("task", "Dry"),
            ("rows", 4095),
            ("updates", 511),
            ("draws", "8_192"),
            ("states", 12),
            ("pairs", 45),
            ("legal_pairs", 43),
            ("positive", -1),
            ("first_positive", ""),
            ("first_positive", 4096),
            ("reward_sum", 92),
            ("mean_epsilon", ""),
            ("mean_epsilon", 0.6),
            ("mean_probability", 0.99),
            ("mean_alpha", 0.2),
            ("half_return", "nan"),
            ("half_return", 1),
            ("final_return", "1e999"),
            ("final_policy", SUCCESS),
            ("half_policy", "0" * 16),
            ("final_policy", "0"),
        ):
            rows = inputs("counts")
            rows[-1][name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                analyze(rows)

    def test_coverage_controls(self):
        for i, change in (
            (0, {"mean_probability": 0.5}),
            (0, {"mean_epsilon": 0.15}),
            (1, {"first_positive": 12}),
            (2, {"pairs": 43}),
            (2, {"final_policy": SUCCESS, "final_return": 1}),
            (3, {"mean_alpha": 0.1}),
        ):
            rows = inputs("counts")
            rows[i].update(change)
            with self.assertRaises(ValueError):
                analyze(rows)

    def test_checks_frozen_constants_before_writing_any_report(self):
        for stream, name, change in (
            ("Coverage", "Rate", {"reference_epsilon": 0.15}),
            ("Online", "Explore", {"reference_alpha": 0.2}),
            ("Online", "MatchedExplore", {"mean_epsilon": 0.15}),
            ("Online", "MatchedExplore", {"mean_alpha": 0.11}),
            ("Online", "MatchedRate", {"mean_epsilon": 0.1}),
            ("Coverage", "MatchedRate", {"mean_alpha": 0.2}),
            ("Coverage", "MatchedExplore", {"half_policy": SUCCESS, "half_return": 1}),
            ("Online", "Rate", {"seed": 83000}),
            ("Online", "Fixed", {"variant": "Both"}),
        ):
            rows = inputs("matched")
            row = next(
                r for r in rows if r["collection"] == stream and r["variant"] == name
            )
            row.update(change)
            out = io.StringIO()
            with self.subTest(change=change), self.assertRaises(ValueError):
                matched.report(source(inputs("counts")), out, source(rows))
            self.assertEqual(out.getvalue(), "")

    def test_changing_a_calibration_arm_invalidates_frozen_means(self):
        for variant, field in (("Rate", "mean_alpha"), ("Explore", "mean_epsilon")):
            rows = inputs("counts")
            for row in rows:
                if row["collection"] == "Online" and row["variant"] == variant:
                    row[field] += 0.01
            with self.assertRaisesRegex(ValueError, "wrong frozen reference"):
                analyze(rows, inputs("matched"))
