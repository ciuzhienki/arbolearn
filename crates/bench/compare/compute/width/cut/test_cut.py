"""Small independent fixtures. No experiment archive or worker is required."""

import struct
import tempfile
import unittest
from pathlib import Path

from audit import Result, quote, seed_pair, verify_trace
from report import FIXED
from review import signatures, stable


def word(x):
    return struct.pack(">d", x).hex()


class CutTest(unittest.TestCase):
    def test_seeds_and_choices(self):
        self.assertEqual(
            seed_pair(bytes(range(16)), "L", 0, 0),
            (5152756796627057529, 1510819215071344728),
        )
        self.assertEqual(FIXED["F", 32], "P16")
        self.assertEqual(FIXED["R", 128], "U4")

    def test_prices(self):
        labels = {0: 1}

        def check(delta, copies=1, player=1):
            text = f"0:3:0:{word(1)}:0:{word(delta)}:{player}:0:0:0,1:{word(-1)},{copies}:{word(1)}"
            return quote(text, True, [0], 1, [3], "L", labels)[4]

        self.assertEqual(check(1 / 3), 1 / 3)
        for args in [(0,), (-1 / 3, 1, -1), (1 / 3, 2)]:
            with self.assertRaises(ValueError):
                check(*args)

    def test_bound_and_stale_parent(self):
        # The payoff is one, with equal offers zero and two. The raw correction
        # gives four thirds. The stored proof bound caps this at five quarters.
        def apply(saved):
            text = f"0:3:0:{word(1)}:{word(1)}:{word(1.25)}:1:0:{word(1)}:{word(saved)}:0:{word(1.25)},1:0,1:{word(2)}"
            return quote(text, True, [0], 1, [3], "D", {0: 1})[4]

        self.assertEqual(apply(1), 1.25)
        with self.assertRaisesRegex(ValueError, "stale parent"):
            apply(0.125)

    def test_altered_mask_or_wrong_action(self):
        def attempt(action, mask):
            x = Result(action, None, 4, 5, 4, 0, 0, 3, 3, 2, 1, 1, 1)
            first = f"0:1:0:{word(1)}:0:0:0"
            second = f"1:1:0:{word(1)}:{word(1)}:{word(1)}:0"
            text = f"0:2:4,0:2,1:2/2:{mask}|{first}|{second}|{first.replace('0:1:', '0:2:')}|{second.replace('1:1:', '1:2:')}"
            verify_trace(x, "M16", text, "R", {0: 0, 1: 1})

        attempt(1, 2)
        with self.assertRaises(ValueError):
            attempt(0, 2)
        with self.assertRaises(ValueError):
            attempt(1, 1)

    def test_clocks_and_missing_file(self):
        line = "S C16 1 2 32 33 32 400 12 7 7 8 evidence"
        self.assertEqual(list(stable(line + " 1 1")), list(stable(line + " 10 21")))
        self.assertNotEqual(
            list(stable(line + " 1 1")),
            list(stable(line.replace(" 33 ", " 32 ") + " 1 1")),
        )
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            signatures(Path(tmp))


if __name__ == "__main__":
    unittest.main()
