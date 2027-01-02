"""Small exact-arithmetic and input checks, independent of any recorded run."""

import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import arithmetic
import review
import screen


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class Single(unittest.TestCase):
    def test_nearest_even(self):
        u = Fraction(2) ** -23
        self.assertEqual(arithmetic.rounded(1 + u / 2), bits(1))
        self.assertEqual(arithmetic.rounded(-1 - 3 * u / 2), bits(-1 - 2 * u))
        self.assertEqual(arithmetic.rounded(Fraction(2) ** -150), 0)
        self.assertEqual(arithmetic.rounded(3 * Fraction(2) ** -150), 2)
        for word in [0, 1, 2, 2**23 - 1, 2**23, 0x7F7FFFFF, 0x80000001]:
            self.assertEqual(arithmetic.rounded(arithmetic.number(word)), word)
        for bad in (-1, True, 2**32, 0x7F800000, 0x7FC00000):
            with self.assertRaises(ValueError):
                arithmetic.number(bad)

    def test_reference_computations(self):
        self.assertEqual(arithmetic.add(1 << 31, 0, 1 << 31), 1 << 31)
        self.assertEqual(arithmetic.add(1 << 31, 0, 0), 0)
        e = 2.0**-23
        x = [bits(1), bits((1 + e) / 16)]
        w = [bits(1 / 16), bits(e - 1)]
        self.assertEqual(arithmetic.dot(x, w), (bits(2.0**-50), bits(0)))
        with self.assertRaises(ValueError):
            arithmetic.example({"input": x, "matrix": w, "fused": 0, "split": 0})

    def test_first_selected_cases(self):
        seeds = list(map(int, (review.HERE / "seeds.txt").read_text().splitlines()))
        self.assertEqual(len(set(seeds)), 16)
        self.assertTrue(all(2**32 < s < 2**64 for s in seeds))
        self.assertEqual(screen.classify(seeds[0]), 2)
        self.assertEqual(screen.classify(seeds[6]), 1)
        self.assertEqual(review.inputs(seeds[6])[2:], (12, 1))

    def test_mismatches_are_visible_before_interpretation(self):
        row = {
            "seed": 71,
            "suffix": 1,
            "before_equal": 1,
            "x86_64_differing": "",
            "aarch64_differing": "suffix",
        }
        self.assertIn("Matched", review.status([row]))
        for method in ("restart", "guard"):
            bad = {**row, "aarch64_differing": method}
            self.assertIn("different restored", review.status([bad]))
        self.assertIn("different initial", review.status([{**row, "before_equal": 0}]))

    def test_fixed_projection(self):
        matrix = [bits(1)] * 127
        item = {
            "online": {
                "witness": None,
                "results": [
                    {"rows": n, "raw": matrix, "hidden": matrix.copy()}
                    for n in review.SIZES
                ],
            }
        }
        counts = {}
        review.projection(item, ("aarch64", "online"), counts)
        self.assertEqual(counts["aarch64", "online", 1]["missing"], 1)
        item["online"]["results"][3]["hidden"][121] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent activation"):
            review.projection(item, ("aarch64", "online"), {})

    def test_archive_required(self):
        with (
            tempfile.TemporaryDirectory() as root,
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            review.run(Path(root))

    def test_updates_and_digest_must_agree(self):
        ref = {"loss": bits(0.25), "state": "a" * 64, "greedy": [[0] * 13] * 2}
        result = {
            **ref,
            "built": 1,
            "active": 2,
            "changes": dict.fromkeys(review.COUNTS, 0),
            "name": "pad",
        }
        self.assertEqual(review.result(ref, result, "pad", (1, 2))["loss"], 0)
        result["loss"] += 1
        with self.assertRaisesRegex(ValueError, "loss changed"):
            review.result(ref, result, "pad", (1, 2))
        result["changes"]["predictions"] = 1
        self.assertEqual(review.result(ref, result, "pad", (1, 2))["loss"], 1)
        result["changes"]["first"] = 1
        with self.assertRaisesRegex(ValueError, "state identity"):
            review.result(ref, result, "pad", (1, 2))
        with self.assertRaisesRegex(ValueError, "table shape"):
            review.result(ref, result, "pad", (1, 1))


if __name__ == "__main__":
    unittest.main()
