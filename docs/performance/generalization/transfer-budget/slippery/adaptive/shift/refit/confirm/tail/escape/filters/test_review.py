"""Check thresholds, complete score reuse, and mixed policy propagation."""

import unittest

from review import (
    escape,
    require_fall,
    restricted,
    stay,
    sufficient_variation,
    tradeoffs,
    trial,
)

SCORES = (-64.0, 0.0, 0.0, -64.0, 0.0, 0.0)
MENU = (0, "-" * 37)


def decision(actions, scores=SCORES):
    return escape.Decision(actions, 37 * 43, scores, 1)


def rows(falls="7"):
    yield [
        "escape",
        "guard",
        "0",
        "96",
        *(["43"] * 37),
        "0" * 36 + "b",
        "0" * 36 + falls,
        "2" * 37,
        *map(str, SCORES),
    ]
    yield ["escape", "move", "2" * 36 + "3", *map(str, SCORES)]


class RestrictionTests(unittest.TestCase):
    def test_masks_apply_to_original_primitive(self):
        self.assertEqual(require_fall("0123", "1230", "1248"), "1230")
        self.assertEqual(require_fall("0123", "1230", "2481"), "0123")
        self.assertEqual(require_fall("0123", "1230", "1040"), "1133")

    def test_integer_threshold(self):
        self.assertFalse(sufficient_variation(197))
        self.assertTrue(sufficient_variation(198))
        for n in (-1, 1185):
            with self.assertRaises(ValueError):
                sufficient_variation(n)

    def test_each_restriction_can_keep_a_distinct_policy(self):
        fall, global_rule, moved, guard = trial(
            rows(), MENU, 0.7, 0, 96, 197, [0] * 37, False
        )
        self.assertIs(fall, moved)
        self.assertIs(global_rule, guard)
        fall, global_rule, moved, guard = trial(
            rows("3"), MENU, 0.7, 0, 96, 198, [0] * 37, False
        )
        self.assertIs(fall, guard)
        self.assertIs(global_rule, moved)
        self.assertEqual(fall.probes, global_rule.probes)

    def test_mixed_policy_recomputes_both_values(self):
        guard = decision("2" * 37)
        proposed = decision("1" * 37)
        mixed = restricted(1.0, MENU[1], guard, proposed, "0" * 36 + "4")
        self.assertEqual(mixed.commands, "2" * 36 + "1")
        self.assertEqual(mixed.scores[3:], (-6400.0, 0.0, 1.0))
        self.assertLess(mixed.scores[0], -64.0)
        self.assertNotEqual(mixed.scores, guard.scores)
        self.assertEqual(mixed.probes, guard.probes)

    def test_reset_retention_and_cost(self):
        guard = decision("2" * 37)
        moved = decision("3" * 37, (-63.0, 0.0, 0.0, -61.0, 0.0, 0.0))
        self.assertAlmostEqual(stay(0.7, "2"), 1.0)
        self.assertAlmostEqual(stay(0.7, "3"), 0.85**64)
        costs = tradeoffs(0.7, [guard], [moved], [guard])
        self.assertEqual(costs[:4], (0, 1, 0, 1))
        self.assertEqual(costs[6], -3.0)
        with self.assertRaises(ValueError):
            stay(0.7, "4")


if __name__ == "__main__":
    unittest.main()
