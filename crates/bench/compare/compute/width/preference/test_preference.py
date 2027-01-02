"""Exercise the descriptive analysis without any observations or compiler."""

import hashlib
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import review
from pilot import check


class Preference(unittest.TestCase):
    def test_selection(self):
        scores = {-3: (12, 0), -2: (5, 9), -1: (8, 6), 0: (-2, 11)}
        self.assertEqual(review.choose(scores), -1)
        for t in review.THRESHOLDS:
            self.assertFalse(review.keep(t * 4, 80, t))
            self.assertTrue(review.keep(t * 4 + 1, 80, t))

    def test_additional_pairs(self):
        for t in review.THRESHOLDS:
            for gain in range(-40, 41):
                for missing in range(5):
                    keep, fragile = review.decision(
                        (80, gain, missing * 20, missing), t
                    )
                    completions = {
                        review.keep(gain + delta, 80 + missing, t)
                        for delta in range(-2 * missing, 2 * missing + 1)
                    }
                    self.assertEqual(fragile, any(x != keep for x in completions))

    def test_discarded_pair_selection(self):
        def block(left):
            pairs = net = Fraction(0)
            for moves, change in ((1, -1), (2, 1)):
                if left >= moves:
                    n, g = block(left - moves)
                    pairs += (1 + n) / 2
                    net += (change + g) / 2
            return pairs, net

        pairs, net = block(3)
        self.assertEqual((pairs, net), (Fraction(15, 8), Fraction(-3, 8)))
        self.assertEqual(net / pairs, Fraction(-1, 5))
        self.assertFalse(review.keep(net, pairs, -2))
        self.assertTrue(review.keep(0, 1, -2))

    def test_strict_domain(self):
        for a in range(-3, 4):
            for b in range(-3, 4):
                op, x = review.crossing(a, b)
                for i in range(21):
                    p = Fraction(i, 20)
                    active = (
                        op == "all" or (op == ">" and p > x) or (op == "<" and p < x)
                    )
                    self.assertEqual(active, (1 - p) * a + p * b > 0)
        self.assertEqual(review.crossing(0, 0), ("tie", None))

    def test_pool_pairing(self):
        # The paired residuals at the root are -1 and +1, with two zero pools.
        op, x, se = review.line([(-2, 0), (0, 2)], 4)
        self.assertEqual((op, x), (">", 0.5))
        self.assertAlmostEqual(se, (8 / 3) ** 0.5 / 4)
        self.assertEqual(review.line([(-1, 1), (-1, 1)], 4), (">", 0.5, 0))

    def test_population_and_error_axes(self):
        gains = {
            (name, i): [x]
            for name, v in {
                "base": (3, 1),
                "cue": (2, 4),
                "swap": (0, 0),
                "flip": (2, 4),
            }.items()
            for i, x in enumerate(v)
        }
        swap, flip = review.boundaries("a", 2, gains, [("cue", "base")])
        self.assertEqual(swap[-6:-4], (">", 0.25))
        self.assertEqual(swap[-3:-1], ("<", 1 / 3))
        self.assertEqual(flip[-3], "all")

    def test_reject_changed_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = path / "checksums"
            manifest.write_text(hashlib.sha256(b"ok").hexdigest() + "  input\n")
            (path / "input").write_bytes(b"ok")
            check(manifest, path, ("input",))
            (path / "input").write_bytes(b"other")
            with self.assertRaises(ValueError):
                check(manifest, path, ("input",))


if __name__ == "__main__":
    unittest.main()
