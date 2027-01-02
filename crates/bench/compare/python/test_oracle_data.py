"""The reference preflight needs only the Python standard library."""

import itertools
import json
import unittest

from oracle_data import parse_reference


def panel(legacy=False):
    # Terminal states make the expected answers independent of every policy setting.
    value = [0.0] * 3
    state = {
        "player": 0,
        "chance": False,
        "value": value,
        "legal": [False] * 4,
        "priors": [0] * 4,
        "child": [1] * 4,
        "reward": [value] * 4,
        "discount": [1] * 4,
    }
    result = {
        "action": -1,
        "visits": [0] * 4,
        "improved": [0] * 4,
        "value": value,
        "policy_value": value,
        "qvalues": [value] * 4,
    }
    states = [state] * 48
    schedules = [(False, 0), (False, 3)]
    header = states
    if not legacy:
        counts = [(17 * i + 5) % 38 for i in range(48)]
        header = {"version": 2, "states": states, "row_budgets": counts}
        schedules.extend([(True, 0), (True, 3), (True, None)])
    lines = [header]
    for stochastic, rule, transform, (variable, candidates) in itertools.product(
        [False, True],
        ["tracking", "puct", "uct"],
        ["gumbel", "standardized"],
        schedules,
    ):
        case = {
            "stochastic": stochastic,
            "options": {
                "budget": 37,
                "rule": rule,
                "transform": transform,
                "candidates": candidates,
            },
            "results": [result] * 48,
        }
        if not legacy:
            case["variable"] = variable
        lines.append(case)
    return lines


def masked_panel():
    header, *cases = panel()
    masks = [[bool(i & (1 << a)) for a in range(4)] for i in range(48)]
    header.update(version=3, exclude=masks)
    # Row 1 is forced after exclusion. Row 3 has no surviving action.
    for i in (1, 3):
        header["states"][i] = dict(
            header["states"][i], legal=[True, True, False, False], priors=[1, 1, 0, 0]
        )
    lines = [header]
    for case in cases:
        for masked in (False, True):
            results = case["results"].copy()
            for i in (1, 3):
                budget = header["row_budgets"][i] if case["variable"] else 37
                result = results[i].copy()
                if not masked:
                    result.update(
                        action=0, visits=[budget, 0, 0, 0], improved=[0.5, 0.5, 0, 0]
                    )
                elif i == 1:
                    result.update(action=1, improved=[0, 1, 0, 0])
                else:
                    result["policy_value"] = None
                results[i] = result
            lines.append({**case, "results": results, "masked": masked})
    return lines


def encode(lines):
    return "\n".join(map(json.dumps, lines))


class OracleDataTest(unittest.TestCase):
    def test_original_and_mixed_panels(self):
        for legacy in (True, False):
            states, counts, cases = parse_reference(encode(panel(legacy)))
            self.assertEqual(len(states), 48)
            self.assertEqual(len(cases), 24 if legacy else 60)
            if legacy:
                self.assertIsNone(counts)
            else:
                self.assertEqual(set(counts), set(range(38)))

    def test_masks_attach_to_only_half_the_cases(self):
        lines = masked_panel()
        states, budgets, cases = parse_reference(encode(lines))
        self.assertEqual((len(states), len(budgets), len(cases)), (48, 48, 120))
        self.assertEqual(sum(case["masked"] for case in cases), 60)
        for case in cases:
            self.assertEqual(
                case.get("exclude"), lines[0]["exclude"] if case["masked"] else None
            )

    def test_reject_nonboolean_missing_and_misordered_masks(self):
        for value in (False, 1, None):
            lines = masked_panel()
            lines[0]["exclude"][1][0] = value
            with self.assertRaisesRegex(ValueError, "boolean exclusion masks"):
                parse_reference(encode(lines))
        lines = masked_panel()
        del lines[1]["masked"]
        with self.assertRaisesRegex(ValueError, "masked"):
            parse_reference(encode(lines))
        lines = masked_panel()
        lines[2]["masked"] = 1
        with self.assertRaisesRegex(ValueError, "unexpected"):
            parse_reference(encode(lines))

    def test_excluded_actions_cannot_receive_visits_policy_or_play(self):
        for row, field, bad, message in [
            (1, "visits", [1, 0, 0, 0], "counts"),
            (1, "action", 0, "action"),
            (1, "improved", [0.5, 0.5, 0, 0], "values"),
            (1, "improved", [0, 0.2, 0, 0], "values"),
            (1, "policy_value", None, "values"),
            (3, "policy_value", [0, 0, 0], "values"),
        ]:
            lines = masked_panel()
            lines[2]["results"][row][field] = bad
            with self.assertRaisesRegex(ValueError, message):
                parse_reference(encode(lines))

    def test_reject_duplicate_missing_or_unexpected_cases(self):
        lines = panel()
        with self.assertRaisesRegex(ValueError, "60 search cases"):
            parse_reference(encode(lines[:25]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_reference(encode([*lines[:-1], lines[1]]))
        for invalid in (False, 3.0, 17):
            lines[1]["options"]["candidates"] = invalid
            with self.assertRaisesRegex(ValueError, "unexpected"):
                parse_reference(encode(lines))

    def test_legal_rows_and_visit_totals_are_checked_before_compilation(self):
        for field, bad, message in [
            ("action", 0, "action"),
            ("visits", [1, 0, 0, 0], "counts"),
            ("visits", [0, False, 0, 0], "counts"),
            ("value", [0, 0, float("nan")], "values"),
            ("qvalues", [[0, 0, 0]] * 3, "values"),
        ]:
            lines = panel()
            lines[1]["results"][0][field] = bad
            with self.assertRaisesRegex(ValueError, message):
                parse_reference(encode(lines))

    def test_reject_wrong_state_order_and_out_of_range_transitions(self):
        lines = panel()
        lines[0]["row_budgets"].reverse()
        with self.assertRaisesRegex(ValueError, "state order"):
            parse_reference(encode(lines))
        lines = panel()
        lines[0]["states"][0]["child"][0] = 48
        with self.assertRaisesRegex(ValueError, "transition"):
            parse_reference(encode(lines))


if __name__ == "__main__":
    unittest.main()
