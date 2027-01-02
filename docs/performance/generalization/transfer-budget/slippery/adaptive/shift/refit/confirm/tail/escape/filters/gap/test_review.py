"""Check the isolated source, stochastic pilot, and calibration denominator."""

import hashlib
import unittest

from review import LAWS, Stats, filters, pilot, records, retention
from tail.escape.filters.gap import sample


class GapTests(unittest.TestCase):
    def test_one_constant_differs_in_the_temporary_source(self):
        original = (sample.ROOT / sample.REFIT).read_bytes()
        updated = sample.replace_laws(original)
        changes = [
            (a, b)
            for a, b in zip(original.splitlines(), updated.splitlines(), strict=True)
            if a != b
        ]
        self.assertEqual(len(changes), 1)
        old, new = changes[0]
        self.assertEqual(updated.replace(new, old), original)
        self.assertEqual(hashlib.sha256(updated).hexdigest(), sample.PATCHED)
        with self.assertRaises(ValueError):
            sample.replace_laws(updated)

    def test_first_law_allows_disagreement(self):
        row = ["escape", "pilot", "2000", "0", "142", "0" * 37]
        self.assertEqual(pilot(iter([row]), 2000, 0), (142, (0,) * 37))
        with self.assertRaisesRegex(ValueError, "alias"):
            next(records(iter([row, ["escape", "same", "0", "0"]]), 2000, False))
        row[-2] = "1185"
        with self.assertRaisesRegex(ValueError, "falls"):
            pilot(iter([row]), 2000, 0)

    def test_count_once_per_history_and_law(self):
        stats = Stats()
        for _ in range(72):
            stats.calibration(2000, LAWS[1], 197)
        stats.calibration(2001, LAWS[1], 198)
        stats.calibration(2000, LAWS[2], 212)
        self.assertEqual(len(stats.counts), 3)
        self.assertEqual(
            sum(map(filters.sufficient_variation, stats.counts.values())), 2
        )
        with self.assertRaisesRegex(ValueError, "drift"):
            stats.calibration(2000, LAWS[1], 198)

    def test_variation_uses_the_exact_cutoff(self):
        scores = ["-64", "0", "0"] * 2
        original = [
            "escape",
            "guard",
            "0",
            "96",
            *(["43"] * 37),
            "0" * 36 + "b",
            "0" * 36 + "3",
            "2" * 37,
            *scores,
        ]
        proposed = ["escape", "move", "2" * 36 + "3", *scores]
        for count, action in ((197, "2"), (198, "3")):
            rows = iter((original, proposed))
            fall, variation, _, guard = filters.trial(
                rows, (0, "-" * 37), 0.83, 0, 96, count, [0] * 37, False
            )
            self.assertEqual(variation.commands[36], action)
            self.assertEqual(fall, guard)

    def test_repeated_action_at_reset(self):
        self.assertAlmostEqual(retention(0.88, "-" * 37, "2"), 1.0)
        self.assertAlmostEqual(retention(0.88, "-" * 37, "3"), 0.94**64)
        self.assertAlmostEqual(retention(0.88, "-" * 36 + "3", "4"), 0.94**64)
        self.assertAlmostEqual(retention(0.8, "-" * 37, "3"), 0.9**64)


if __name__ == "__main__":
    unittest.main()
