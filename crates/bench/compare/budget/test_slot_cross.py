"""Verify the slot experiment's controls and paired contrast signs."""

import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import slot_cross as study


def case(task="Lake", law="S", offset=0, **changes):
    states, _, draws, trust = study.TASKS[task]
    moves = {
        "Lake": "00000x0x000xx00x",
        "Cliff": "0" * 37 + "x" * 11,
        "Contracts": "000000000",
    }
    row = dict.fromkeys(study.HEADER, 0)
    row.update(
        task=task,
        law=law,
        panel=9010,
        seed=9010000 + offset,
        trust=trust,
        draws_a=draws,
        draws_b=draws,
        roots=len(states),
    )
    for form in study.FORMS:
        for budget in study.BUDGETS:
            row[f"{form}{budget}_moves"] = moves[task]
            row[f"{form}{budget}_rows"] = len(states) * budget
    row.update(changes)
    return {k: str(v) for k, v in row.items()}


def side(**changes):
    return study.parse(case(**changes))[2]


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=study.HEADER)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


class Controls(unittest.TestCase):
    def test_disallow_out_of_range_actions_and_changes_to_forced_moves(self):
        for fields in (
            {"n8_moves": "40000x0x000xx00x"},
            {"n8_moves": "0000000x000xx00x"},
            {"task": "Contracts", "n8_moves": "700000010"},
            {"task": "Cliff", "n8_moves": "0" * 37},
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "action|policy"),
            ):
                side(**fields)

    def test_reject_changes_without_a_corresponding_slot_intervention(self):
        for fields in (
            {"n8_rows": 87, "duplicates": 1},
            {"u8_rows": 87, "duplicates": 1, "unequal": 1},
            {"m8_rows": 87, "extra": 1},
            {"task": "Contracts", "m128_rows": 127},
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "changed control"),
            ):
                side(**fields)

    def test_consistent_policy_score_and_layout_within_each_fit(self):
        with self.assertRaisesRegex(ValueError, "same policy"):
            study.check_pair(
                side(),
                side(law="AB", duplicates=0, **{f"{f}8_j": 1 for f in study.FORMS}),
            )
        with self.assertRaisesRegex(ValueError, "slot mismatch"):
            study.check_pair(side(extra=1), side(law="AB"))
        with self.assertRaisesRegex(ValueError, "AB layout"):
            study.check_pair(side(extra=1), side(law="AB", extra=1))

    def test_reject_invalid_costs_nonfinite_results_and_corrupt_controls(self):
        for fields in (
            {"draws_a": -1},
            {"draws_b": 703},
            {"roots": 10},
            {"n128_rows": 1409},
            {"e8_j": "NaN"},
            {"bellman_error": 2e-9},
            {"task": "Contracts", "duplicates": 1},
            {"trust": "inf"},
            {"unequal": 1},
            {"duplicates": 3, "extra": 2},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                side(**fields)

    def test_check_work_returns_and_action_changes_in_historical_replay(self):
        sides = {"S": side(extra=1), "AB": side(law="AB", duplicates=1)}
        ref = case()
        ref.update(sab_changed8="0", sab_changed128="0")
        for law in ("s", "ab"):
            ref[law + "_changes"] = "0"
            for b in study.BUDGETS:
                ref[f"{law}{b}_j"] = "0"
                ref[f"{law}{b}_rows"] = ref[f"n{b}_rows"]
        study.check_reference(ref, sides)
        for field in (
            "ab8_j",
            "s128_rows",
            "sab_changed8",
            "s_changes",
            "draws_a",
            "trust",
        ):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "historical"),
            ):
                study.check_reference(ref | {field: "1"}, sides)


class Effects(unittest.TestCase):
    def test_signs_and_telescope_across_splits_added_slots_and_merge(self):
        s = side(
            duplicates=1,
            extra=1,
            unequal=1,
            n8_moves="10000x0x000xx00x",
            n8_j=0.75,
            u8_moves="20000x0x000xx00x",
            u8_j=0.25,
            e8_moves="30000x0x000xx00x",
            e8_j=0.5,
        )
        ab = side(law="AB", duplicates=2, m128_moves="10000x0x000xx00x", m128_j=0.75)
        study.check_pair(s, ab)
        effects = study.measures(s, ab)
        self.assertEqual(
            [effects[f"R_{x}"] for x in ("nu", "ue", "em", "nm")],
            [0.5, -0.25, 0.5, 0.75],
        )
        self.assertEqual(effects["S_nu_moves8"], 1)
        self.assertEqual(effects["S_nu_gain8"], -0.5)
        self.assertEqual(effects["AB_m_loss"], 0)
        self.assertEqual(effects["G8_nm"], -0.75)
        self.assertEqual(effects["G128_nm"], -0.75)

    @patch.object(study, "PANELS", (9010,))
    @patch.object(study, "FITS", 2)
    @patch.object(study, "history", new=lambda _: {})
    def test_pairing_is_independent_of_order_and_retains_unchanged_fits(self):
        rows = [
            case(task, law, i)
            for law in ("AB", "S")
            for task in study.TASKS
            for i in range(2)
        ]
        results = study.analyze(table(rows), None)
        loss = [r for r in results if r["metric"] == "R_nm"]
        self.assertEqual(len(loss), len(study.TASKS))
        self.assertTrue(all(r["n"] == r["ties"] == 2 for r in loss))
        for bad in (rows[:-1], rows + rows[:1], rows[1:6] + rows[7:]):
            with self.assertRaisesRegex(
                ValueError, "unpaired|duplicate law|incomplete"
            ):
                study.analyze(table(bad), None)


if __name__ == "__main__":
    unittest.main()
