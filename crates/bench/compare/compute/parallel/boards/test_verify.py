"""Cross-check handmade positions with an independent point-by-point replay."""

import unittest

from verify import policy_mask, verify_history


def _neighbors(index):
    row, col = divmod(index, 19)
    for y, x in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if 0 <= y < 19 and 0 <= x < 19:
            yield y * 19 + x


_NEIGHBORS = [tuple(_neighbors(i)) for i in range(361)]


def _play(board, color, point):
    """Apply captures locally without checking history. Use 1 for Black and 2 for White."""
    if board[point]:
        return None
    cells = bytearray(board)
    cells[point] = color

    def remove_if_dead(start):
        stones = {start}
        stack = [start]
        while stack:
            for neighbor in _NEIGHBORS[stack.pop()]:
                if not cells[neighbor]:
                    return
                if cells[neighbor] == cells[start] and neighbor not in stones:
                    stones.add(neighbor)
                    stack.append(neighbor)
        for stone in stones:
            cells[stone] = 0

    for neighbor in _NEIGHBORS[point]:
        if cells[neighbor] == 3 - color:
            remove_if_dead(neighbor)
    remove_if_dead(point)
    return bytes(cells)


def _oracle(actions):
    boards = [bytes(361)]
    masks = []
    for turn in range(len(actions) + 1):
        color = 1 + turn % 2
        board = boards[-1]
        choices = {}
        for point in range(361):
            after = _play(board, color, point)
            if after is not None and after not in boards:
                choices[point] = after
        masks.append(set(choices) | {361})
        if turn < len(actions):
            boards.append(choices[actions[turn]])
    return boards, masks


class Verify(unittest.TestCase):
    def replay(self, actions):
        boards, masks = _oracle(actions)
        self.assertTrue(verify_history(iter(actions), map(iter, masks)))
        return boards, masks

    def test_shape_and_policy(self):
        values = [0.0] * 362
        values[0] = 1
        self.assertTrue(verify_history([], [policy_mask(iter(values))]))
        values[0] = -1
        values[361] = 1
        self.assertTrue(verify_history([0], [range(362), policy_mask(values)]))
        for bad in (values[:-1], values + [0]):
            with self.assertRaises(ValueError):
                policy_mask(bad)
        for bad in (True, 1.2, -0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "invalid policy entry"):
                policy_mask([bad, *values[1:]])

    def test_wrong_roots_and_moves(self):
        _, masks = self.replay([0, 18, 19, 360])
        for invalid in (masks[:-1], masks + [set()], [range(361), *masks[1:]]):
            with self.assertRaises(ValueError):
                verify_history([0, 18, 19, 360], invalid)
        for entry in (-1, 0, 1.5, 362):
            with self.assertRaises(ValueError):
                verify_history([], [[*range(362), entry]])
        with self.assertRaisesRegex(ValueError, "invalid or duplicate"):
            verify_history([], [[False, *range(1, 362)]])
        for move in (-1, True, 0.0, 361, 362):
            with self.assertRaises(ValueError):
                verify_history([move], masks)
        with self.assertRaisesRegex(ValueError, "root 2 missing"):
            verify_history([0, 18, 19, 360], [*masks[:2], masks[2] - {19}, *masks[3:]])
        with self.assertRaisesRegex(ValueError, "extra \\[360"):
            verify_history([0, 18, 19, 360], [*masks[:-1], masks[-1] | {360}])
        with self.assertRaisesRegex(ValueError, "illegal move 0"):
            verify_history([0, 0], masks)

    def test_row_boundaries(self):
        _, masks = self.replay([17, 360, 37])
        self.assertNotIn(18, masks[-1])
        self.assertIn(19, masks[-1])

    def test_two_captures_precede_suicide(self):
        boards, masks = self.replay([20, 1, 2, 19, 38, 360, 0])
        self.assertIn(0, masks[-2])
        self.assertEqual((boards[-1][0], boards[-1][1], boards[-1][19]), (1, 0, 0))

    def test_single_and_multiple_suicide(self):
        _, masks = self.replay([1, 360, 19])
        self.assertNotIn(0, masks[-1])
        boards, masks = self.replay([0, 19, 360, 20, 359, 2, 1])
        self.assertIn(1, masks[-2])
        self.assertEqual(boards[-1][:2], bytes(2))
        self.assertIn(0, masks[-1])

    def test_ko_threat_and_recapture(self):
        boards, masks = self.replay([1, 0, 360, 20, 359, 38, 19, 300, 301, 0])
        self.assertEqual(_play(boards[7], 2, 0), boards[6])
        self.assertNotIn(0, masks[7])
        self.assertIn(0, masks[9])
        self.assertNotIn(19, masks[10])

    def test_six_ply_triple_ko(self):
        # The first, second, and third ko occupy the top left, top right, and bottom left.
        black = [1, 18, 36, 56, 343, 360, 359]
        white = [0, 20, 38, 17, 342, 324, 304]
        setup = [move for pair in zip(black, white, strict=True) for move in pair]
        actions = [*setup, 19, 37, 323, 0, 18]
        boards, masks = self.replay(actions)
        self.assertEqual(_play(boards[-1], 2, 342), boards[len(setup)])
        self.assertNotIn(342, masks[-1])
        with self.assertRaisesRegex(ValueError, "illegal move 342"):
            verify_history([*actions, 342], masks)

    def test_positional_superko_across_players(self):
        # White's two stones disappear at 17. Black at 2 would then erase three stones and repeat root 8 with White to move.
        actions = [16, 19, 36, 20, 37, 21, 360, 3, 0, 18, 1, 17]
        boards, masks = self.replay(actions)
        self.assertIn(17, masks[11])
        self.assertEqual(_play(boards[12], 1, 2), boards[8])
        self.assertNotIn(2, masks[12])
        with self.assertRaisesRegex(ValueError, "extra \\[2"):
            verify_history(actions, [*masks[:-1], masks[-1] | {2}])


if __name__ == "__main__":
    unittest.main()
