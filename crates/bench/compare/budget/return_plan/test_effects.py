"""Check the action partition and accounting of interacting replacements."""

import unittest

from effects import MODELS, check, contributions, differences, valid_policy


class Interventions(unittest.TestCase):
    def sample(self):
        row = {
            "seed": "7",
            "short": "000x",
            "base": "101x",
            "other_short": "000x",
            "other": "012x",
            "effects": "0:0:0|1:0.25:2|2:1:-1",
        }
        for model in MODELS:
            for i in range(8):
                row[f"{model}{i}"] = str(int(i == 7))
        return row

    def test_interaction_is_shared_in_any_order(self):
        # Two changes matter only together. The last is a separate loss.
        table = [0, 0, 0, 4, -3, -3, -3, 1]
        self.assertEqual(contributions(table), [2.0, 2.0, -3.0])

    def test_state_contributions_and_group_effects_are_distinct(self):
        row = self.sample()
        self.assertEqual(differences(row), {0: 1, 1: 2, 2: 4})
        result = check(row, {"seed": "7", "A_128": 0, "MS_128": 1}, 7)
        self.assertEqual(result["true"], [1 / 3] * 3)
        self.assertEqual(result["states"][1], (0.25, 2.0))

    def test_incomplete_or_contradictory_evidence(self):
        row = self.sample()
        for field, value in [
            ("effects", "1:0.25:2|2:1:-1"),
            ("effects", "0:0:0|1:0:2|2:1:-1"),
            ("effects", "0:0:0|1:1:2|2:1:-2"),
            ("effects", "0:9:0|1:1:2|2:1:-1"),
            ("true7", "2"),
            ("ac0", "nan"),
            ("other", "0122"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(row | {field: value}, {"seed": "7", "A_128": 0, "MS_128": 1}, 7)

    def test_legality_in_each_task(self):
        self.assertTrue(valid_policy("Lake", "03030x2x111xx12x"))
        self.assertFalse(valid_policy("Lake", "03030x2x111xx121"))
        self.assertTrue(valid_policy("Cliff", "0" * 37 + "x" * 11))
        self.assertFalse(valid_policy("Cliff", "9" * 37 + "x" * 11))
        self.assertTrue(valid_policy("Contracts", "700000000"))
        self.assertFalse(valid_policy("Contracts", "700001000"))

    def test_an_absent_class_changes_no_score(self):
        row = self.sample()
        row["base"] = row["other"]
        row["effects"] = ""
        for field in ("true7", "a7", "ac7"):
            row[field] = "0"
        reference = {"seed": "7", "A_128": 0, "MS_128": 0}
        self.assertEqual(check(row, reference, 7)["true"], [0, 0, 0])
        with self.assertRaises(ValueError):
            check(row | {"a3": "1"}, reference, 7)


if __name__ == "__main__":
    unittest.main()
