"""Exercise the model format and split rules without training records or a GPU."""

import unittest
from unittest.mock import Mock, patch

import source

# First legal move at every turn. The three passes leave White to play.
MOVES = list(
    bytes.fromhex(
        "1312110901001a020a0b03040810250c0506400d4014402119201822281d15160e0f"
        "07171f1e2a262729322b2c2d2e2f37"
    )
)
ROOT = (0x7E7E7F7F7F, 0x84FF8181808080, 1, 0)
# Synthetic WDL labels only check the required format and coverage.
VALUES = [(a, int(a == 48)) for a in [48, 49, 51, 52, 53, 54, 57, 58]]


class Replay(unittest.TestCase):
    def test_player_and_child_coordinates(self):
        self.assertEqual(source.position({"moves": MOVES, "values": VALUES}), ROOT)
        children = source.children(ROOT)
        self.assertEqual(children[48], (0x84FC8080808080, 0x1037F7F7F7F7F, 0, 0))
        self.assertEqual(list(children), [a for a, _ in VALUES])

    def test_reject_malformed_history_or_incomplete_labels(self):
        for moves in ([64] + MOVES, MOVES[:-1], MOVES + [64]):
            with self.assertRaises(ValueError):
                source.position({"moves": moves, "values": VALUES})
        for values in (
            VALUES[1:],
            VALUES[::-1],
            [(48, True)] + VALUES[1:],
            [(48, -2)] + VALUES[1:],
            [(a, -1) for a, _ in VALUES],
        ):
            with self.assertRaises(ValueError):
                source.position({"moves": MOVES, "values": values})

    def test_canonical_pair_has_one_shared_orientation(self):
        self.assertEqual(source.canonical(1, 1 << 63), (1, 1 << 63))
        self.assertEqual(source.canonical(1 << 56, 1 << 7), (1, 1 << 63))
        self.assertNotEqual(source.canonical(1, 6), source.canonical(6, 1))
        self.assertEqual(len(set(map(tuple, source.D4))), 8)

    def test_panel_rejects_leakage_from_roots_and_children(self):
        def mirror(x):
            return int.from_bytes(x.to_bytes(8, "little"), "big")

        flipped = mirror(ROOT[0]), mirror(ROOT[1]), 0, 1
        keys = source.check_roots([ROOT], set())
        self.assertEqual(len(keys), 9)
        self.assertEqual(keys, source.check_roots([flipped], set()))
        for key in keys:
            with self.assertRaisesRegex(ValueError, "overlapping"):
                source.check_roots([flipped], {key})
        with self.assertRaisesRegex(ValueError, "symmetric"):
            source.check_roots([ROOT, flipped], set())
        for invalid in ([], [(*ROOT[:3], 2)], [(1, (1 << 50) - 1, 0, 0)]):
            with self.assertRaises(ValueError):
                source.check_roots(invalid, set())


class Inputs(unittest.TestCase):
    def test_model_shape_and_little_endian_words(self):
        self.assertEqual(source.PARAMETERS, 418944)
        with patch.object(source, "PARAMETERS", 2):
            self.assertEqual(
                source.binary([1, -0.0]), bytes.fromhex("0000803f00000080")
            )
            for bad in ([], [1], [1, float("nan")], [True, 0]):
                with self.assertRaises(ValueError):
                    source.binary(bad)

    def test_file_boundaries_and_fingerprints(self):
        self.assertEqual(source.lines([(1, 2, 0, 1)]), b"1 2 0 1\n")
        self.assertEqual(source.lines([(1, 2), (5, 8)]), b"1 2\n5 8\n")
        with self.assertRaisesRegex(ValueError, "original record"):
            source.extract(b"{}")
        file = Mock()
        file.read_bytes.return_value = b"1 2\n"
        with self.assertRaisesRegex(ValueError, "exclude.txt"):
            source.load_exclude(file)


if __name__ == "__main__":
    unittest.main()
