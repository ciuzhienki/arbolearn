"""Synthetic checks for the frozen leaf source comparisons."""

import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import leaf_cross as study


def case(task="Lake", panel=9300, offset=0, search=("A", "s", 8), **edits):
    states, width, draws, trust = study.TASKS[task]
    moves = {
        "Lake": "00000x0x000xx00x",
        "Cliff": "0" * 37 + "x" * 11,
        "Contracts": "000000000",
    }[task]
    model, alloc, budget = search
    row = dict.fromkeys(study.HEADER, 0)
    row.update(
        panel=panel,
        seed=panel * 1000 + offset,
        task=task,
        trust=trust,
        model=model,
        alloc=alloc,
        budget=budget,
        roots=len(states),
        draws_a=draws,
        draws_b=draws,
        rows=budget * len(states),
        visited=width * len(states),
    )
    for p in study.POLICIES:
        row[p + "_j"] = -5 if task == "Cliff" else 0
        row[p + "_moves"] = moves
    row.update(edits)
    return {k: str(v) for k, v in row.items()}


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=study.HEADER)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


class Inputs(unittest.TestCase):
    def test_bad_search_metadata_and_coverage(self):
        for fields in (
            {"panel": 9302},
            {"seed": 9300256},
            {"trust": "nan"},
            {"draws_a": 0},
            {"roots": 10},
            {"model": "AB"},
            {"alloc": "A"},
            {"budget": 64},
            {"rows": 43},
            {"rows": 89},
            {"visited": 10},
            {"visited": 45},
            {"identity_error": 1.1e-9},
            {"chain_error": 1e-14},
            {"task": "Contracts", "chain_error": "inf"},
            {"task": "Contracts", "one_s_moves": "200000000"},
            {"s_moves": "0000000000000000"},
            {"x_j": "inf"},
            {"one_x_j": "nan"},
            {"one_x_j": 1.01},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                study.parse(case(**fields), {})

    def test_only_diagnostics_have_to_stay_on_the_visited_support(self):
        other = "10000x0x000xx00x"
        study.parse(case(visited=11, play_moves=other), {})
        with self.assertRaisesRegex(ValueError, "exceed support"):
            study.parse(case(visited=11, x_moves=other), {})

    def test_grid_scores_and_trust_are_fixed_but_contract_rates_vary(self):
        seen = {}
        study.parse(case(), seen)
        with self.assertRaisesRegex(ValueError, "inconsistent score"):
            study.parse(case(offset=1, play_j=0.2), seen)
        with self.assertRaisesRegex(ValueError, "changed calibration"):
            study.parse(case(trust=study.TASKS["Lake"][3] + 1e-12), seen)
        for i in (0, 1):
            r = case(task="Contracts", offset=i)
            r.update({p + "_j": str(i) for p in study.POLICIES})
            study.parse(r, seen)

    def test_require_each_search_once_and_preserve_one_step_controls(self):
        rows = [case(search=s) for s in study.SEARCHES]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            study.read(table(rows[1:]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.read(table([*rows, rows[-1]]))
        rows[-1]["one_s_moves"] = "10000x0x000xx00x"
        with self.assertRaisesRegex(ValueError, "missing actions"):
            study.read(table(rows))
        rows[-1]["visited"] = "43"
        with self.assertRaisesRegex(ValueError, "winner still"):
            study.read(table(rows))
        for name in study.POLICIES[1:]:
            rows[-1][name + "_moves"] = "10000x0x000xx00x"
        study.read(table(rows))
        # A shared missing action can change both choices in the same
        # state. Changing a second state requires a second missing action.
        rows[-1]["one_x_moves"] = "20000x0x000xx00x"
        study.read(table(rows))
        rows[-1]["one_x_moves"] = "02000x0x000xx00x"
        with self.assertRaisesRegex(ValueError, "missing actions"):
            study.read(table(rows))
        rows[-1]["visited"] = "42"
        for name in ("one_s", "s", "x"):
            rows[-1][name + "_moves"] = "11000x0x000xx00x"
        rows[-1]["one_x_moves"] = "12000x0x000xx00x"
        study.read(table(rows))

    def test_lower_index_can_enter_tolerance_on_reduced_support(self):
        # If the top score is removed, a lower index can now tie with the
        # old choice even when that old choice is still visited.
        rows = [
            case(search=s, one_s_moves="20000x0x000xx00x", s_moves="20000x0x000xx00x")
            for s in study.SEARCHES
        ]
        rows[-1].update(visited="43", one_s_moves="10000x0x000xx00x")
        study.read(table(rows))


class Effects(unittest.TestCase):
    def test_signed_effects_of_allocation_and_reread_are_distinct(self):
        stats = study.effects(
            {
                "play_s": 3,
                "play_x": 1,
                "q_ss": 4,
                "q_sx": 0,
                "q_xs": 8,
                "q_xx": 6,
                "one_ss": 1,
                "one_sx": 3,
                "one_xs": 1,
                "one_xx": 3,
            }
        )
        self.assertEqual(stats["q_direct"], -3)
        self.assertEqual(stats["q_alloc"], 5)
        self.assertEqual(stats["q_delta"], 2)
        self.assertEqual(stats["play_minus_q"], -4)
        self.assertEqual(stats["one_alloc"], 0)
        self.assertEqual(stats["q_minus_one_direct"], -5)
        self.assertEqual(stats["q_minus_one_alloc"], 5)

    def test_a_gain_in_one_direction_does_not_hide_the_other_loss(self):
        runs = {}
        for search in study.SEARCHES:
            model, alloc, budget = search
            early = budget == 8
            high = (model == "A") == early
            edits = (
                {"s_j": 0.5, "s_moves": "10000x0x000xx00x"}
                if high and alloc == "s"
                else {}
            )
            runs[search] = study.parse(case(search=search, **edits), {})[2]
        stats, losses = study.paired(runs)
        self.assertEqual(stats["gain", "q_ss"], 0)
        self.assertEqual(stats["loss", "q_ss"], 0.25)
        self.assertEqual(stats["event", "q_ss"], 0.5)
        self.assertEqual(stats["loss", "q_delta"], -0.25)
        self.assertEqual(losses["a_q_ss"], 0.5)
        self.assertEqual(losses["b_q_ss"], 0)
        self.assertEqual(losses["q_delta_gain"], 0)
        self.assertEqual(losses["q_delta_j8"], -0.25)
        self.assertEqual(losses["q_delta_j128"], -0.25)

    def test_epsilon_affects_event_counts_only(self):
        for x in (study.EPS, study.EPS / 2):
            endpoints = study.endpoints(x, 0)
            self.assertEqual(endpoints["loss"], x)
            self.assertEqual(endpoints["event"], 0)
        self.assertEqual(study.endpoints(study.EPS * 2, 0)["event"], 1)

    def test_screen_is_strict_on_loss_and_excludes_the_forced_control(self):
        rows = [
            {
                "panel": panel,
                "task": task,
                "metric": metric,
                "name": "q_delta",
                "n": study.FITS,
                "mean": -2 if metric == "gain" else -3,
                "se": 1,
            }
            for panel in study.PANELS
            for task in study.TASKS
            for metric in ("loss", "gain")
        ]
        rows[-1]["mean"] = -100
        self.assertTrue(study.screen(rows))
        for i, bound in ((0, -2), (1, -2.1)):
            bad = [*rows]
            bad[i] = {**rows[i], "mean": bound}
            self.assertFalse(study.screen(bad))
        for bad in (rows[1:], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                study.screen(bad)

    @patch.object(study, "FITS", 2)
    def test_paired_se_and_reallocation_counts(self):
        rows = []
        for panel in study.PANELS:
            for task in study.TASKS:
                for i, model in enumerate("AB"):
                    for search in study.SEARCHES:
                        if task == "Lake" and search == (model, "s", 8):
                            rows.append(
                                case(
                                    task,
                                    panel,
                                    i,
                                    search,
                                    s_j=0.5,
                                    s_moves="10000x0x000xx00x",
                                )
                            )
                        else:
                            rows.append(case(task, panel, i, search))
        tables = study.analyze(table(rows))
        for row in tables["summary"]:
            if (
                row["task"] == "Lake"
                and row["metric"] == "loss"
                and row["name"] == "q_delta"
            ):
                # The losing direction switches. Both paired changes are
                # -0.25 and the SE must be exactly zero.
                self.assertEqual(row["mean"], -0.25)
                self.assertEqual(row["se"], 0)
        for row in tables["work"]:
            changed = int(
                row["task"] == "Lake" and row["budget"] == 8 and row["alloc"] == "s"
            )
            self.assertEqual(row["q_s_x_moves"], changed)
            self.assertEqual(row["q_realloc_moves"], changed)
            self.assertEqual(row["one_realloc_moves"], 0)

    @patch.object(study, "FITS", 2)
    def test_registered_work_counts_and_replay_do_not_depend_on_row_order(self):
        rows = [
            case(task, panel, i, search)
            for panel in study.PANELS
            for task in study.TASKS
            for i in range(2)
            for search in study.SEARCHES
        ]
        with self.assertRaisesRegex(ValueError, "missing fit"):
            study.analyze(table(rows[8:]))
        result = study.analyze(table(rows))
        self.assertEqual(result, study.analyze(table(reversed(rows))))
        self.assertEqual(len(result["summary"]), 6 * 5 * 20)
        self.assertTrue(all(r["n"] == 2 for r in result["summary"]))
        self.assertFalse(study.screen(result["summary"]))
        self.assertEqual(len(result["losses"]), 12)
        self.assertEqual(sum(r["draws"] for r in result["losses"]), 8 * 3200)
        self.assertEqual(sum(r["roots"] for r in result["work"]), 4 * 8 * 49)
        self.assertEqual(sum(r["visits"] for r in result["work"]), 4 * 4 * 136 * 49)
        rows[0]["identity_error"] = "1e-15"
        other = study.analyze(table(rows))
        self.assertNotEqual(result["losses"][0]["sha256"], other["losses"][0]["sha256"])


if __name__ == "__main__":
    unittest.main()
