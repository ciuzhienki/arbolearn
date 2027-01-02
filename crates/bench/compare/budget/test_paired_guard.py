"""Synthetic checks for workload accounting, source matching and screening."""

import csv
import io
import sys
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paired_guard as pg


def example(task="Lake", source="A", seed=9300000, changed=True):
    states, width, draws, _ = pg.TASKS[task]
    roots = len(states)
    contract = task == "Contracts"
    live = 9 if contract else roots
    prior = 16 if contract else roots * width
    moves = {
        "Lake": "00000x0x000xx00x",
        "Cliff": "0" * 37 + "x" * 11,
        "Contracts": "0" * 9,
    }[task]
    row = dict.fromkeys(pg.HEADER, 0)
    row.update(
        panel=seed // 1000,
        task=task,
        seed=seed,
        source=source,
        draws=2 * draws,
        roots=roots,
        rows8=8 * roots,
        rows128=128 * roots,
        changed=int(changed),
    )
    for name, work in zip(
        pg.WORK,
        (
            2 * prior,
            prior,
            0 if source == "AB" else 2 * prior,
            (2 * live + 2) * changed,
            (4 * live + 4) * changed,
            (8 * live + 16) * changed,
        ),
        strict=True,
    ):
        row[name + "_rows"] = row[name + "_slots"] = work
    for name in pg.METHODS:
        swap = changed and name != "short"
        row[name + "_moves"] = "1" + moves[1:] if swap else moves
        row[name + "_j"] = (-8.0 if task == "Cliff" else 0.5) + (0.25 if swap else 0)
    return row


def old(row):
    return {
        (row["source"], "x", n): SimpleNamespace(
            rows=row[f"rows{n}"],
            scores={"play": row[m + "_j"]},
            moves={"play": row[m + "_moves"]},
        )
        for n, m in zip(pg.BUDGETS, ("short", "long"), strict=True)
    }


def parse(row, historical=None):
    return pg.parse(
        [str(row[k]) for k in pg.HEADER],
        (row["panel"], row["task"], row["seed"]),
        row["source"],
        historical if historical is not None else old(row),
        {},
    )


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, pg.HEADER)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


class Guards(unittest.TestCase):
    def test_robust_switch_must_be_allowed_by_both_checks(self):
        row = example()
        for g in ("pooled", "pair"):
            reject = {g + "_moves": row["short_moves"], g + "_j": row["short_j"]}
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                parse(row | reject)
        with self.assertRaisesRegex(ValueError, "third"):
            parse(row | {"pooled_moves": "2" + row["short_moves"][1:]})
        parse(row | {"robust_moves": row["short_moves"], "robust_j": row["short_j"]})

    def test_costs_do_not_charge_one_for_the_two_searches_or_critic(self):
        a, ab = (parse(example(source=s)) for s in ("A", "AB"))
        self.assertEqual(pg.deployment(a, "one")["cost"], 88)
        self.assertEqual(pg.deployment(a, "long")["cost"], 88 + 44 + 88 + 11 + 128 * 11)
        self.assertEqual(pg.deployment(ab, "short")["cost"], 88 + 44 + 11 + 8 * 11)
        both = 88 + 44 + 88 + 2 * 11 + (8 + 128) * 11
        for method, work in zip(pg.GUARDS, (24, 48, 104), strict=True):
            self.assertEqual(pg.deployment(a, method)["cost"], both + work)
        unchanged = parse(example(changed=False))
        self.assertEqual(pg.deployment(unchanged, "robust")["cost"], both)

    def test_branch_slots_may_differ_from_rows(self):
        row = example()
        for stage in pg.WORK:
            row[stage + "_slots"] *= 2
        r = parse(row)
        robust = pg.deployment(r, "robust")
        self.assertEqual(robust["cost"], 2 * (88 + 44 + 88 + 104) + 138 * 11)
        self.assertEqual(robust["guard_rows"], 104)

    def test_bad_scores_and_costs_are_rejected(self):
        for edits in (
            {"rows8": 89},
            {"roots": 12},
            {"draws": 0},
            {"changed": 2},
            {"one_j": "nan"},
            {"robust_j": 0.1},
            {"proof_error": 1.1e-9},
            {"solve_slots": 89},
            {"critic_slots": 89},
            {"pooled_rows": 23},
            {"pair_rows": 47},
            {"robust_rows": 103},
            {"pair_slots": 145},
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                parse(example() | edits)
        with self.assertRaisesRegex(ValueError, "unchanged"):
            parse(example(changed=False) | {"proof_error": 1e-14})
        with self.assertRaisesRegex(ValueError, "branch"):
            parse(example(task="Contracts") | {"prior_slots": 17})
        with self.assertRaisesRegex(ValueError, "duplicate AB"):
            parse(example(source="AB") | {"critic_rows": 44, "critic_slots": 44})

    def test_history_and_identical_proposals_are_checked(self):
        row = example()
        for edit in (
            {"rows128": 128},
            {"short_j": 0.4},
            {"short_moves": "2" + row["short_moves"][1:]},
        ):
            with self.assertRaisesRegex(ValueError, "historical"):
                parse(row | edit, old(row))
        group = {s: parse(example(source=s)) for s in pg.SOURCES}
        pg.check_fit(group)
        group["A"].robust_moves = row["short_moves"]
        with self.assertRaisesRegex(ValueError, "identical proposals"):
            pg.check_fit(group)

    def test_loss_and_retained_gains_are_paired_after_clipping(self):
        group = {s: parse(example(source=s)) for s in pg.SOURCES}
        group["A"].long_j = 0.25
        group["A"].robust_j = 0.5
        group["B"].robust_j = 0.9
        data = pg.within_fit(group)
        self.assertEqual(data["cross", "long"]["loss"], 0.125)
        self.assertEqual(data["cross", "long"]["event"], 0.5)
        self.assertEqual(data["cross", "robust"]["retained"], 0.125)
        self.assertEqual(data["cross", "robust"]["loss"], 0)
        self.assertEqual(data["AB", "robust"]["retained"], 0.25)
        group["A"].robust_j = 0.5 - 1e-12
        r = pg.outcomes(group["A"], "robust")
        self.assertGreater(r["loss"], 0)
        self.assertEqual(r["event"], 0)

    def test_screen_includes_other_source_and_strict_cheaper_condition(self):
        rows = [
            {
                "group": "cross",
                "control_group": g,
                "control": m,
                "delta_loss": -3,
                "loss_se": 1,
                "delta_j": 3,
                "j_se": 1,
                "delta_cost": 1,
            }
            for g, m in product(pg.GROUPS, pg.METHODS)
            if (g, m) != ("cross", "robust")
        ]
        self.assertTrue(all(pg.screen(rows).values()))
        rows[0]["delta_j"] = 2
        rows[1]["delta_loss"] = -2
        self.assertFalse(pg.screen(rows)["loss"])
        self.assertFalse(pg.screen(rows)["short"])
        rows[-1]["delta_j"] = 0
        self.assertFalse(pg.screen(rows)["cost"])
        rows[-1]["delta_cost"] = 0
        self.assertTrue(pg.screen(rows)["cost"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pg.screen(rows[1:])

    @patch.object(pg, "FITS", 2)
    def test_compact_panels_export_only_deployable_inputs(self):
        history, rows = {}, []
        for key in pg.fit_keys():
            _, task, seed = key
            history[key] = {}
            for model in pg.SOURCES:
                row = example(task, model, seed)
                if model != "AB":
                    history[key].update(old(row))
                rows.append(row)
        policies = list(pg.policies(history))
        self.assertEqual(
            pg.INPUT, ["task", "seed", "source", "rows8", "rows128", "short", "long"]
        )
        self.assertEqual(len(policies), 24)
        self.assertEqual(
            policies[0],
            ("Lake", 9300000, "A", 88, 1408, "00000x0x000xx00x", "10000x0x000xx00x"),
        )
        self.assertEqual(policies[-1][:3], ("Contracts", 9301001, "B"))
        analysis = pg.analyze(table(rows), history)
        self.assertEqual(len(analysis["cases"]), 12)
        self.assertEqual(len(analysis["summary"]), 72)
        self.assertEqual(len(analysis["contrasts"]), 132)
        for bad in (rows[1:], rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                pg.analyze(table(bad), history)


if __name__ == "__main__":
    unittest.main()
