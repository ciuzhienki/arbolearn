"""Check incomplete batches, eligibility, selection, and matched cost identities."""

import unittest
from collections import Counter
from unittest.mock import patch

import stage
from frames import CHECKS, Sample
from review import calibrated, contrasts, safety
from scheduler import ALL, CAPS, SERIAL, Proposal, inspect, play


def example(gap, hit, price=10):
    samples = []
    for n in CHECKS:
        counts = [0] * 9
        counts[4] = min(n, hit // 2)
        counts[2] = n - counts[4]
        samples.append(Sample(n, n * price, n * 3, tuple(counts), 0))
    return Proposal(0, 1, gap, tuple(samples), ())


class BudgetTests(unittest.TestCase):
    def test_no_look_into_partial_batch(self):
        t = example(3, 16)
        self.assertEqual(inspect(t), 160)
        for limit in (1, 159, 160, 161):
            v = play([t], "round", limit)
            self.assertEqual(v.steps, min(160, limit))
            self.assertEqual(v.mask, int(limit >= 160))
            self.assertEqual(v.partial, limit if limit < 160 else 0)
            self.assertEqual(v.high, 48)
        self.assertEqual(play([t], "gap", 0).steps, 0)

    def test_active_and_exhausted(self):
        empty = Proposal(0, 0, 1, (), ())
        tracks = [empty, example(7, 32), example(1, 16), example(2, 512)]
        for name in ALL:
            self.assertEqual(play([empty], name, 100).mask, 0)
            for cap in range(0, 5000, 17):
                result = play(tracks, name, cap)
                self.assertEqual(result.steps, min(cap, sum(map(inspect, tracks))))
                self.assertLessEqual(result.low, result.high)
        self.assertEqual(play(tracks, "round", 320).mask, 4)
        self.assertEqual(play(tracks, "slot", 320).mask, 2)
        self.assertEqual(play(tracks, "gap", 320).mask, 4)
        self.assertEqual(play(tracks, "wide", 320).mask, 2)

    def test_shared_candidate_is_exposed_only_on_the_subset(self):
        from scheduler import parse

        for side in (0, 1):
            rows = iter(
                [
                    "P 32 32 32 33 0 0 40 8 0:16:51 1:16:38",
                    "P 32 48 48 49 1 0 30 5",
                    f"R {1 if side else 65} 3",
                ]
            )
            with patch("scheduler.games", return_value=()) as fn:
                first, other = parse(
                    rows,
                    {0, 1},
                    side,
                    Counter(),
                    Counter(),
                    Counter() if side else None,
                )
                self.assertIs(other, first if side else None)
                self.assertEqual(fn.call_count, 2)

    def test_equal_gaps_use_slots(self):
        pool = [example(1, 16)] * 8
        for mode in ALL:
            self.assertEqual(play(pool, mode, 400).mask, 3)

    def test_held_out_choice(self):
        values = Counter()
        for cap in CAPS:
            for mode, x, y in zip(SERIAL, (1, 2, 0), (5, 3, 9), strict=True):
                values["dev", cap, mode] = x
                values["validation", cap, mode] = y
        self.assertEqual(calibrated(values)[0], dict.fromkeys(CAPS, "slot"))
        self.assertEqual(calibrated(Counter())[0], dict.fromkeys(CAPS, "slot"))

    def test_signs_and_empty_risk(self):
        t = {(c, m): y for c in CAPS for m, y in zip(ALL, (1, 2, 3, 4), strict=True)}
        self.assertEqual(contrasts(t, dict.fromkeys(CAPS, "slot")), (-2, 2, 0, 2))
        self.assertEqual(safety(Counter(pools=16384))[1:], ("-", 0))

    def test_side_panel_is_balanced(self):
        self.assertEqual(stage.SIZE["a"] // 8, stage.DIRECT)
        rows = stage.blocks("a", "0" * 64)
        self.assertEqual(sum(next(rows)[0][-1] for _ in range(32)), 4)
        self.assertFalse(next(stage.blocks("dev", "1" * 64))[0][-1])


if __name__ == "__main__":
    unittest.main()
