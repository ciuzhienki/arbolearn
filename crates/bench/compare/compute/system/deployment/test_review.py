"""Regression tests without archived data or Burn."""

import struct
import tempfile
import unittest
from pathlib import Path

import review


def witness():
    scores = struct.pack(">4d", 1.0, 1.0, -1.0, 3.0)
    payload = bytearray(scores * 18)
    stream = review.Draw(13)
    for j in range(8):
        explore = stream(4) == 0
        if j % 2 == 0:
            action, p = 1 - stream(2), 0.5
        elif explore:
            action = [2, 0][stream(2)]
            p = 0.875 if action == 0 else 0.125
        else:
            stream(1)
            action, p = 0, 0.875
        payload.extend(struct.pack(">Qd4Q", action, p, *stream.words))
    return payload


class TestDeployment(unittest.TestCase):
    def test_actions_scores_and_state(self):
        payload = witness()
        review.check_trace(payload.hex(), 0, 13)
        for i in (0, 320, 576, 584, 592, 959):
            bad = payload.copy()
            bad[i] ^= 1
            with self.assertRaises(ValueError):
                review.check_trace(bad.hex(), 0, 13)
        with self.assertRaises(ValueError):
            review.check_trace(payload.hex(), 0, 14)

    def test_block_sum_preserves_unequal_durations(self):
        pairs = []
        for i in range(16):
            pairs.extend(
                [(0, [1000] * 6, [1000] * 6), (1, [3000] * 6, [3000 - 40 * i] * 6)]
            )
        # Each block saves i percent, although every first pair breaks even.
        row = review.effects(pairs, 3)
        self.assertEqual(row[:7], (2, 1.7, 0, 7.5, 2, 13, 0))
        self.assertEqual(row[-1], 0)
        self.assertEqual(review.effects(pairs, 0)[4:6], (None, None))

    def test_truncation_and_wrong_order(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "missing or extra"),
        ):
            review.review(Path(folder))
        prefix = "H 1 2 3\nF 0 0 3 792\n"
        with self.assertRaises(ValueError):
            review.parse(prefix)
        with self.assertRaisesRegex(ValueError, "wrong execution order"):
            review.parse(prefix + "D 2 2 1 1 1 1 00\n")


if __name__ == "__main__":
    unittest.main()
