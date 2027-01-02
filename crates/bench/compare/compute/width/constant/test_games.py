"""Offline examples for the independent whole-game reader."""

import unittest

from games import check_game

WIN = 0x3FF0000000000000
LOSS = 0xBFF0000000000000

# Black wins 44 to 20 after a forced pass and two more placements.
BLACK = bytes.fromhex(
    "1a222d122136142c0a1516203f111d0d19253517100b0c04283433022a3e051e"
    "032901132e313d30322f3809260e002b0f27183b3a373c081f394006074040"
)
WHITE = bytes.fromhex(
    "1312111415222d0e212a1d2007252b34332c3b1a32313829183d1e193c103026"
    "3e0a1f16081702030b040535282f0c39363a272e0f373f06090d400040014040"
)
DRAW = bytes.fromhex(
    "13222d1415362a0d2c122125262e1e160c1d11100f173f342b050931333b1907"
    "04020a200001180b2729352f3703083e3d3c301a3a2832381f39060e4040"
)
DOWN = bytes((4, 0, 8, 1, 12, 2, 16, 3, 20))
ACROSS = bytes((5, 0, 6, 1, 7, 2, 8, 3, 10, 4))


class GameTests(unittest.TestCase):
    def test_othello_both_colors_and_draw(self):
        for case in (0, 2):
            check_game(case, BLACK, WIN)
            check_game(case, WHITE, LOSS)
            check_game(case, DRAW, 0)

    def test_empty_squares_at_termination(self):
        # All remaining discs are Black. Even here both passes are required.
        moves = bytes((19, 18, 17, 11, 4, 43, 51, 20, 29))
        check_game(0, moves + bytes((64, 64)), WIN)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            check_game(0, moves, WIN)

    def test_pass_and_terminal(self):
        for moves in (b"", BLACK[:-1], BLACK[:-2], BLACK + bytes([64]), BLACK + b"\0"):
            with self.assertRaises(ValueError):
                check_game(0, moves, WIN)
        with self.assertRaisesRegex(ValueError, "unforced"):
            check_game(2, bytes([64]) + WHITE, LOSS)

    def test_illegal_placement(self):
        for prefix in ((0,), (27,), (19, 19), (65,)):
            with self.assertRaisesRegex(ValueError, "move"):
                check_game(0, bytes(prefix), WIN)

    def test_hex_axes_and_diagonals(self):
        for case in (1, 3):
            check_game(case, DOWN, WIN)
            check_game(case, ACROSS, LOSS)
        # The other diagonal does not connect.
        with self.assertRaisesRegex(ValueError, "unfinished"):
            check_game(1, bytes((0, 1, 6, 2, 12, 3, 18, 4, 24)), WIN)

    def test_bad_hex_sequences(self):
        for moves in (b"", DOWN[:-1], DOWN + b"\x05", bytes([25]), bytes([1, 1])):
            with self.assertRaises(ValueError):
                check_game(3, moves, WIN)

    def test_result_bits_and_encoding(self):
        for case, moves, bits in (
            (0, WHITE, WIN),
            (2, DRAW, 1 << 63),
            (1, DOWN, LOSS),
            (3, ACROSS, 0),
            (1, DOWN.hex(), WIN),
            (1, DOWN.hex().encode(), WIN),
            (1, DOWN, -1),
            (1, DOWN, 1 << 64),
            (4, BLACK, WIN),
        ):
            with self.assertRaises(ValueError):
                check_game(case, moves, bits)


if __name__ == "__main__":
    unittest.main()
