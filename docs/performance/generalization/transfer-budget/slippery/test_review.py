"""Regression cases for the finite-horizon evaluation and evidence checks."""

import unittest

import review


class Slippery(unittest.TestCase):
    def test_one_unobserved_fall_can_make_the_reset_absorbing(self):
        roots = review.decisions()
        before, _, after, _ = zip(
            *(roots[3277006, 0, 96, s][0] for s in review.LIVE), strict=True
        )
        self.assertEqual(before[:36], after[:36])
        self.assertEqual((before[36], after[36]), (2, 1))
        self.assertEqual(review.edge(36, 1), (36, 36, 36, 1))
        self.assertAlmostEqual(review.values(before)[36][0], -612.0497810489)
        result, goal, falls = review.values(after)[36]
        self.assertEqual((result, goal), (-2176, 0))
        self.assertAlmostEqual(falls, 64 / 3)

    def test_an_initiation_without_risk_can_still_fall_on_the_next_step(self):
        # At 24 the skill goes up, right or back to reset. Only right keeps
        # the option active. From 25 its next right command can fall.
        commands = [0] * 37
        commands[24] = 4
        self.assertEqual(review.edge(24, 4)[-1], 0)
        self.assertEqual(review.values(commands, 1)[24], (-1, 0, 0))
        result, goal, falls = review.values(commands, 2)[24]
        self.assertEqual(goal, 0)
        self.assertAlmostEqual(result, -13)
        self.assertAlmostEqual(falls, 1 / 9)
        self.assertAlmostEqual(review.forward(commands, (24,), 2)[2], 1 / 9)

    def test_keep_the_vote_when_all_visited_moves_are_excluded(self):
        line = ["slip", "1", "36", "0", "96", "4", "0", "2", "2", "4", "-123", "1", "1"]
        self.assertEqual(review.read(line)[1], ([2] * 4, [0, 1, 1, 1]))
        line[-1] = "0"
        with self.assertRaisesRegex(ValueError, "initial fall count"):
            review.read(line)
        line[-1] = "1"
        line[2] = "0"
        with self.assertRaisesRegex(ValueError, "impossible observed fall"):
            review.read(line)


if __name__ == "__main__":
    unittest.main()
