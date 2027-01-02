"""Synthetic checks of sampling and exact play. No study key or data required."""

import hashlib
import unittest
from unittest.mock import patch

import boards


class Openings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(boards, "_value", side_effect=AssertionError("label access")):
            cls.roots = boards.positions("00" * 32)

    def test_public_example(self):
        self.assertEqual(len(self.roots), 128)
        for i, root in enumerate(self.roots):
            self.assertEqual(64 - (root[0] | root[1]).bit_count(), 4 if i < 64 else 8)
            self.assertEqual(root[3], 0)
            self.assertGreaterEqual(len(boards.legal(root)), 2)
        self.assertEqual(len(boards.observations(self.roots)), 673)
        self.assertEqual(
            hashlib.sha256(boards.encode(self.roots)).hexdigest(),
            "e8401601cdf630e50de6d712deb7cb42792363c5d64bbddf627f525b4fb6510b",
        )
        self.assertEqual(boards.encode([(12, 3, 0, 0)]), b"12 3 0 0\n")

    def test_every_score_in_the_public_example(self):
        # Exhaustive minimax on an array independently checked each triple of root index, square, and shifted outcome.
        data = bytearray()
        for i, root in enumerate(self.roots):
            values = boards.wdl(root)
            self.assertEqual(set(values), boards.legal(root))
            for action, wdl in sorted(values.items()):
                data.extend((i, action, wdl + 1))
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "f9f5493a8cccb2e95ede990a38d346985c7f99e39c93349de30f848629044334",
        )
        self.assertEqual(set(boards.wdl(self.roots[0]).values()), {-1})
        self.assertEqual(set(boards.wdl(self.roots[64]).values()), {-1, 0, 1})

    def test_key_domain_and_rejection(self):
        for key in ("A0" * 32, "00" * 31, "x" * 64, "00" * 32 + "\n", bytes(32)):
            with self.assertRaises(ValueError):
                boards.positions(key)
        stream = iter([255, 254, 9])
        self.assertEqual(boards._choose(stream, 3), 2)
        self.assertEqual(next(stream), 9)
        self.assertEqual(boards.legal(boards.START), {19, 26, 37, 44})
        self.assertEqual(
            boards._opening(4, iter([0] * 56)),
            (252386917987958912, 4935759852742852479, 0, 0),
        )

    def test_symmetry_and_board_validation(self):
        def reflect(x):
            return int.from_bytes(x.to_bytes(8, "big"), "little")

        own, opp, player, _ = self.roots[0]
        flipped = (reflect(own), reflect(opp), 1 - player, 0)
        with self.assertRaisesRegex(ValueError, "repeated"):
            boards.observations([self.roots[0], flipped])
        self.assertEqual(boards._canonical((1, 1 << 63, 1, 0)), (1, 1 << 63))
        with self.assertRaises(ValueError):
            boards.observations([(own, opp, player, 1)])
        for invalid in [(1, 1, 0, 0), (1 << 64, 0, 0, 0), (1, 2, False, 0)]:
            with self.assertRaises(ValueError):
                boards.legal(invalid)


class ExactPlay(unittest.TestCase):
    def test_forced_pass_and_double_pass(self):
        # White owns B1. Black can take it at A1 after White passes.
        forced = (2, boards.FULL ^ 3, 1, 0)
        self.assertEqual(boards.wdl(forced), {64: -1})
        self.assertEqual(boards.wdl(boards._next(forced)[64]), {0: 1})
        # A1 is isolated by B1, the sole empty square. Neither side can play.
        stopped = (1, boards.FULL ^ 3, 0, 0)
        second = boards._next(stopped)[64]
        self.assertEqual(boards.wdl(second), {64: 1})
        self.assertEqual(boards.legal(boards._next(second)[64]), set())

    def test_last_flip_and_terminals(self):
        # A1 flips just B1. Starting with 30 discs gives a draw.
        for n in (31, 32, 33):
            own = (1 << n) - 4
            for player in (0, 1):
                self.assertEqual(
                    boards.wdl((own, boards.FULL ^ (1 | own), player, 0)), {0: n - 32}
                )
        self.assertEqual(boards.wdl((3, boards.FULL ^ 3, 1, 0)), {})
        self.assertEqual(boards.wdl((boards.FULL ^ 1, 0, 0, 0)), {})
        with self.assertRaises(ValueError):
            boards.wdl(boards.START)


if __name__ == "__main__":
    unittest.main()
