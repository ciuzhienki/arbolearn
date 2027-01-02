"""Exercise skipped and paid menus within a single allocation."""

import hashlib
import unittest

import repeat
from generalize.test_transfer import fixture


class Skips(unittest.TestCase):
    def read(self, skipped, paid="1,64,1,64"):
        root, menu = fixture()
        data = [(None, root, 0, menu)] * 8
        costs = (0, 64) + (32,) * 6
        cells = [skipped, paid, *(["1,32,1,32"] * 6)]
        row = ["D", "exact", "100", "10", "0", *cells]
        digest = hashlib.sha256()
        observed = repeat.checked_arm(row, "exact", costs, data, 0.65, digest)
        full = "\t".join(["exact", *cells]) + "\n"
        self.assertEqual(digest.digest(), hashlib.sha256(full.encode()).digest())
        return observed.moves

    def test_correct_first_choice_is_checked_and_hashed(self):
        self.assertEqual(self.read("0,0,1,0,0"), (0,) + (1,) * 7)

    def test_skipped_field_does_not_weaken_other_checks(self):
        for skipped in ("0,0,1,0", "0,0,1,0,1", "0,0,1,0,0,0", "1,0,1,0,0"):
            with self.assertRaises(ValueError):
                self.read(skipped)
        for paid in ("1,64,1,63", "1,64,1,64,0", "0,64,1,64"):
            with self.assertRaises(ValueError):
                self.read("0,0,1,0,0", paid)


if __name__ == "__main__":
    unittest.main()
