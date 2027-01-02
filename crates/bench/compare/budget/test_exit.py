"""Exercise the first-exit controls on tiny panels of paired fits."""

import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit as study


def case(task="Lake", offset=0, reduced=False, panel=9020):
    states, width, draws, trust = study.TASKS[task]
    roots = len(states)
    moves, a, b, c = {
        "Lake": ("00000x0x000xx00x", 0.5, 0.25, 0.75),
        "Cliff": ("0" * 37 + "x" * 11, -12, -15, -13),
        "Contracts": ("0" * 9, 3 + offset / 100, 2, 1),
    }[task]
    contract = task == "Contracts"
    reserved, live = (22, 9) if contract else (18, roots)
    budget = 128 - reserved if reduced else 128
    paired, targets, slots = (2, 2, 2) if contract else (6, 3, 9)
    row = {
        "task": task,
        "panel": panel,
        "seed": panel * 1000 + offset,
        "trust": trust,
        "draws_a": draws,
        "draws_b": draws,
        "roots": roots,
        "live": live,
        "legal_rows": roots * width + live - roots,
        "bound": reserved * roots,
        "reserved": reserved,
        "budget": budget,
        "s_rows": 8 * roots,
        "l_rows": budget * roots,
        "differ": 1,
        "paired_slots": paired,
        "targets": targets,
        "target_slots": slots,
        "loops": 2 if contract else 1,
        "max_self": 0.9 if contract else 0.45,
        "exit_error": 0,
        "x_rows": 4 + 2 * targets,
        "x_slots": 2 * (paired + slots),
    }
    for p in study.POLICIES:
        if p in "lcj":
            row[p + "_moves"] = ("2" if reduced else "1") + moves[1:]
            row[p + "_j"] = c if reduced else b
        else:
            row[p + "_moves"] = moves
            row[p + "_j"] = a
    return row


def timing(pair):
    for order in range(4):
        arm = study.ARMS[(pair[0]["seed"] + order) % 4]
        r = pair[arm.endswith("r")]
        yield {k: r[k] for k in (*study.KEY, "budget", "roots", "l_rows")} | {
            "order": order,
            "arm": arm[0],
            "scan_rows": 0 if arm == "L128" else r["legal_rows"],
            "post_rows": r["x_rows"] if arm[0] == "X" else 0,
            "post_slots": r["x_slots"] if arm[0] == "X" else 0,
            "moves": r[arm[0].lower() + "_moves"],
            "ns": 1000 + r["seed"] % 1000,
        }


def stream(columns, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    text.seek(0)
    return text


def panels():
    cases, costs = [], []
    for panel in study.PANELS:
        for task in study.TASKS:
            for i in range(study.FITS):
                pair = [case(task, i, reduced, panel) for reduced in (False, True)]
                cases.extend(pair)
                costs.extend(timing(pair))
    return cases, costs


def analyze(cases, costs=None):
    return study.analyze(
        stream(study.CASES, cases),
        None if costs is None else stream(study.COSTS, costs),
    )


@patch.object(study, "FITS", 2)
class Exit(unittest.TestCase):
    def test_decomposition_and_charged_work_do_not_depend_on_input_order(self):
        cases, costs = panels()
        table = analyze(reversed(cases), reversed(costs))
        self.assertFalse(study.screen(table))
        lake = {r["metric"]: r for r in table if r["task"] == "Lake"}
        for metric, mean in {
            "X128-L128": 0.25,
            "X128-J128": 0.25,
            "Xr-L128": 0.25,
            "Xr-Lr": -0.25,
            "Lr-L128": 0.5,
            "Xr-L128_moves": 1,
            "Xr-L128_loss": -0.25,
            "L128_loss": 0.25,
            "Cr_slots": 6,
            "Jr_slots": 21,
            "Xr_slots": 30,
            "Xr-L128_work": 30 - 198,
        }.items():
            self.assertEqual(lake[metric]["mean"], mean)
        self.assertEqual(lake["L128_loss"]["positive"], 2)
        self.assertEqual(lake["S_loss"]["ties"], 2)
        self.assertEqual(lake["draws_a"]["total"], 2 * 704)

    def test_reject_partial_duplicate_and_extra_data(self):
        cases, costs = panels()
        for q, t in (
            (cases[1:], costs),
            (cases[:-2], costs[:-4]),
            (cases + cases[:1], costs),
            (cases, costs[1:]),
            (cases, costs + costs[:1]),
            (cases, [costs[1], *costs[1:]]),
            (cases, [costs[0] | {"seed": 9020256}, *costs[1:]]),
        ):
            with self.assertRaises(ValueError):
                analyze(q, t)

    def test_malformed_headers_and_truncated_records(self):
        for columns in (study.CASES, study.COSTS):
            header = ",".join(columns)
            for text in (header + ",ns\n", header + "\n9020,Lake,9020000\n"):
                with self.assertRaises(ValueError):
                    list(study.records(io.StringIO(text), columns))

    def test_preserve_zero_work_and_subthreshold_changes(self):
        cases, _ = panels()
        for r in cases:
            if r["task"] == "Lake" and r["budget"] == 128:
                if r["seed"] % 2:
                    r.update(dict.fromkeys(study.POST, 0))
                    for p in "lcj":
                        r[p + "_moves"] = r["p_moves"]
                        r[p + "_j"] = r["p_j"]
                else:
                    r.update(l_j=0.5 - 1e-10, c_j=0.5 - 1e-10, j_j=0.5 - 1e-10)
        lake = {r["metric"]: r for r in analyze(cases) if r["task"] == "Lake"}
        self.assertEqual(lake["X128_slots"]["mean"], 15)
        self.assertEqual(lake["X128-L128"]["ties"], 2)
        self.assertGreater(lake["X128-L128"]["mean"], 0)
        self.assertEqual(lake["X128-L128"]["min_mean_omit_one"], 0)

    def test_reject_corrupt_control_scores_and_work(self):
        cases, _ = panels()
        for changed in (
            {"loops": 0, "max_self": 0},
            {"j_moves": "30000x0x000xx00x"},
            {"s_j": 0.1},
            {"s_rows": 87},
            {"x_j": "nan"},
            {"max_self": "inf"},
            {"max_self": 0.49},
            {"exit_error": 2e-9},
            {"differ": 2},
            {"reserved": 17},
            {"bound": 192, "reserved": 18},
            {"x_rows": 11},
            {"x_slots": 29},
            {"target_slots": 10},
            {"legal_rows": 40},
            {"l_rows": 128 * 11 + 1},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                analyze([cases[0] | changed, *cases[1:]])

    def test_grid_scores_stay_fixed_across_seeds_and_contracts_x_matches_h(self):
        cases, _ = panels()
        cases[2].update(l_j=0.125, c_j=0.125, j_j=0.125)
        with self.assertRaisesRegex(ValueError, "same policy"):
            analyze(cases)
        cases, _ = panels()
        r = next(row for row in cases if row["task"] == "Contracts")
        r.update(h_moves=r["l_moves"], h_j=r["l_j"])
        with self.assertRaisesRegex(ValueError, "Contracts X/H"):
            analyze(cases)

    def test_reject_unmatched_deployment_timings(self):
        cases, costs = panels()
        for key in (
            "order",
            "roots",
            "l_rows",
            "budget",
            "scan_rows",
            "post_rows",
            "post_slots",
            "moves",
            "ns",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(cases, [costs[0], costs[1] | {key: 0}, *costs[2:]])

    def test_screen_requires_both_contrasts_in_the_same_two_tasks_and_timings(self):
        cases, costs = panels()
        self.assertEqual(
            study.screen(analyze(cases)), ["deployment timings unavailable"]
        )
        table = analyze(cases, costs)
        for r in table:
            if (r["panel"], r["task"], r["metric"]) in (
                (9020, "Lake", "X128-L128"),
                (9021, "Cliff", "Xr-L128"),
            ):
                r["min_mean_omit_one"] = 0
        self.assertIn("fewer than two", study.screen(table)[0])

    def test_single_group_can_fail_each_screen(self):
        table = analyze(*panels())
        rows = {r["metric"]: r for r in table if r["task"] == "Lake"}
        rows["Xr-L128"]["mean"] = -1e-12
        rows["X128-L128_loss"]["mean"] = 1e-12
        rows["Xr_ns"]["p95"] += 1
        self.assertEqual(
            study.screen(table),
            [
                "9021 Lake X128 greater shortfall",
                "9021 Lake Xr negative mean",
                "9021 Lake slower p95",
            ],
        )


class Timing(unittest.TestCase):
    @patch.object(study, "FITS", 20)
    @patch.object(study, "PANELS", (9020,))
    def test_p95_uses_nearest_rank_and_ignores_single_outlier_in_twenty(self):
        cases, costs = panels()
        for t in costs:
            if t["arm"] == "X" and t["budget"] != 128:
                t["ns"] = 9000 if t["seed"] % 20 == 19 else t["ns"] - 10
        table = analyze(cases, costs)
        self.assertFalse(study.screen(table))
        result = next(r for r in table if r["metric"] == "Xr_ns")
        self.assertEqual(result["median"], 999.5)
        self.assertEqual(result["p95"], 1008)
        self.assertEqual(result["maximum"], 9000)
        self.assertEqual(result["max_seed"], 9020019)


if __name__ == "__main__":
    unittest.main()
