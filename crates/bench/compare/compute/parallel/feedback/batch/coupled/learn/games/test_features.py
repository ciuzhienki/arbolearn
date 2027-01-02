"""Ordinary board checks with no service, game records, or fitting."""
# usage: python3 -BS test_features.py

import unittest

from features import PASS, ROW, UNIT, Q, actions, board_at, near, twice, verify


def prior(moves):
    board, seen = board_at(moves)
    p = [0] * 362
    for i, _ in verify._plays(board, bool(len(moves) % 2), seen):
        p[i] = 1
    p[PASS] = 1
    return p


class Local(unittest.TestCase):
    def test_capture_and_boundaries(self):
        moves = (1, 0)
        weights = prior(moves)
        outputs = dict(actions(moves, weights, -Q))
        capture = outputs[19]
        self.assertEqual(len(capture), 24)
        self.assertEqual(capture[5], -1.0)
        self.assertEqual(capture[11], 1.0)
        self.assertEqual(capture[14], 1 / 6)
        self.assertEqual(outputs[18][14], 0.0)
        self.assertEqual(near(18, 19), 19)
        self.assertEqual(outputs[PASS][8:], [1] + [0] * 14 + [1])
        self.assertEqual(ROW.size, 232)

    def test_save_threatened_stone(self):
        moves = (0, 1)
        weights = prior(moves)
        outputs = dict(actions(moves, weights, 0))
        self.assertEqual(outputs[19][15], 1 / 6)
        self.assertEqual(outputs[19][16], 2 / 12)
        self.assertEqual(outputs[20][15], 0.0)
        weights[0] = 1
        with self.assertRaises(ValueError):
            list(actions(moves, weights, 0))

    def test_integer_bounds(self):
        self.assertEqual([twice(q) for q in (-Q, 0, Q)], [2270549, UNIT, 123967790])


if __name__ == "__main__":
    unittest.main()
