"""Check pairing and the revision decision without an archive."""

import math
import unittest

from report import Comparison, averages, prefer_revision, timings


class SplitCheck(unittest.TestCase):
    def test_rotations_decode_forward_and_backward_and_keep_the_median(self):
        layouts = ("abecd", "bcade", "cdbea", "decab", "eadbc")
        stream = "".join(group + group[::-1] for group in layouts)
        durations = [str((ord(k) - 96) * 8) for k in stream]
        durations[-1] = "1000000"
        expected = dict(zip("abcde", range(1, 6), strict=True))
        self.assertEqual(timings(",".join(durations), layouts, 8), expected)
        for values in (durations[:-1], ["0", *durations[1:]], durations + ["1"]):
            with self.assertRaises(ValueError):
                timings(",".join(values), layouts, 8)

    def test_grouping_by_seed_precedes_resampling(self):
        def arm(value):
            return {"a": 1, "b": value, "c": 1, "d": 1, "e": 1}

        cases = {"first": [arm(2), arm(9)], "second": [arm(8), arm(1)]}
        values = averages(cases)
        self.assertEqual(values["ed"], [0.0, 0.0])
        self.assertAlmostEqual(values["bd"][0], math.log(4))
        self.assertAlmostEqual(values["bd"][1], math.log(3))
        cases["first"].pop()
        with self.assertRaises(ValueError):
            averages(cases)

    def test_thresholds_apply_to_each_host_before_rounding(self):
        prior = {"hw1": Comparison(1.05, 0.95, 1.1), "hw4": Comparison(1.0, 1.0, 1.05)}
        good = Comparison(1.01, 1.05, 1.20)
        after = dict.fromkeys(prior, good)
        self.assertTrue(prefer_revision(prior, after))
        for host in prior:
            for bad in (
                good._replace(mean=1.02),
                good._replace(worst=1.200001),
                good._replace(control=1.050001),
                good._replace(control=0.949999),
            ):
                self.assertFalse(prefer_revision(prior, {**after, host: bad}))
        prior["hw1"] = Comparison(1.039999, 1.0, 1.1)
        self.assertFalse(prefer_revision(prior, after))
        with self.assertRaises(ValueError):
            prefer_revision(prior, {"hw4": good})


if __name__ == "__main__":
    unittest.main()
