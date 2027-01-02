"""Exercise actual rollouts, charged prefixes, and statistical boundaries without archives."""

import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import review
from compare import ALPHA, contrast, upper


class Checks(unittest.TestCase):
    def test_severe_threshold(self):
        self.assertIsNone(upper(0, 0))
        self.assertEqual(upper(10, 10), 1.0)
        self.assertAlmostEqual((1 - upper(0, 2048)) ** 2048, ALPHA)
        self.assertLess(upper(2, 2048), 0.005)
        self.assertGreater(upper(3, 2048), 0.005)
        self.assertGreater(upper(2, 1000), 0.005)
        p = upper(2, 2048)
        cdf = sum(math.comb(2048, k) * p**k * (1 - p) ** (2048 - k) for k in range(3))
        self.assertAlmostEqual(cdf, ALPHA)

    def test_unlocked_selection(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            review.selection("blind", "changed scores")

    def test_independent_replay(self):
        with TemporaryDirectory() as temp:
            trial = review.build(Path(temp))

            def sample(width, mode):
                cmd = [trial, "343", "2", mode]
                raw = subprocess.check_output([*cmd, "generate"])
                data, banks, bills = review.decode(
                    raw, "development" if width == 5 else "blind1", 2
                )
                self.assertEqual(len(banks.splitlines()), width * 2)
                self.assertTrue(all(len(b) == len(review.BILL) for b in bills))
                self.assertEqual(
                    raw, subprocess.check_output([*cmd, "replay"], input=banks)
                )
                bad = raw.splitlines()
                fields = bad[1].split()
                fields[11] = b"1"
                bad[1] = b" ".join(fields)
                with self.assertRaisesRegex(ValueError, "budget"):
                    review.decode(
                        b"\n".join(bad), "development" if width == 5 else "blind1", 2
                    )
                return data

            dev = sample(5, "select")
            config, controls = review.tune(dev, dev)
            self.assertEqual(len(controls.splitlines()), 73)
            self.assertEqual(len(config), 8)
            data = sample(7, config)
            effects = review.summarize(data, data)["effects.tsv"].splitlines()
            self.assertEqual(len(effects), 99)
            self.assertTrue(
                all(len(s.split("\t")) == len(effects[0].split("\t")) for s in effects)
            )
            row = data[4, "Flip"][1]
            x = [row._replace(reward=-1100.0)] * 20
            self.assertEqual(contrast(x, x, 1)[1:], ("unresolved", False))
            y = [row._replace(reward=-1000.0)] * 20
            self.assertEqual(contrast(x, y, 1)[0][21:23], [20, 0])


if __name__ == "__main__":
    unittest.main()
