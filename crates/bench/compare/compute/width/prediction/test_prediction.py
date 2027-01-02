"""Archive-free checks of the prediction-weight comparison."""

import unittest
from types import SimpleNamespace

import replay


class PredictionTests(unittest.TestCase):
    def test_slow_pairs(self):
        plays = {}
        for i, condition in enumerate(replay.design.CASES):
            x, y = (5_000_000, 5_000_001) if i == 0 else (5_000_000, 2_500_000)
            plays[*condition, "W16"] = SimpleNamespace(ns=x)
            plays[*condition, "T16"] = SimpleNamespace(ns=y)
        group = [SimpleNamespace(plays=plays)]
        method, n, ratio, med, slow, excess, short = replay.clocks(group, "W16")
        self.assertEqual(("W16", 8, 2, 1, -1, 2), (method, n, med, slow, excess, short))
        self.assertAlmostEqual(40_000_000 / 22_500_001, ratio)
        for play in plays.values():
            play.ns = 6_000_000
        self.assertEqual((8, 0, "-"), replay.clocks(group, "W16")[-3:])

    def test_separate_effect_and_risk(self):
        def part(gain, harm=0, excess=0):
            return replay.report.Difference((gain, gain), 1, 1, 1, excess, harm)

        for gain, harm, excess, expected in [
            (-0.10, 0.05, 0.01, (2, 1, 1)),
            (-0.10001, 0, 0, (2, 0, 1)),
            (0, 0.051, 0, (2, 1, 0)),
            (0, 0.03, 0.011, (2, 1, 0)),
        ]:
            parts = [part(0.02), part(0.04), part(gain, harm, excess)]
            self.assertEqual(expected, replay.secondary(parts)[2:])
        pending = replay.report.Difference((0, 0.06), 1, 1, 1, 0.006, 0.006)
        self.assertEqual((0, 0, 0), replay.secondary([pending] * 3)[2:])

    def test_overlap_key_does_not_depend_on_play(self):
        def draw(task, play):
            unit = replay.design.Unit(task, 3, 82, play, bytes(16), 0)
            return replay.identity(unit)

        for task in replay.design.TASKS:
            self.assertEqual(draw(task, 101), draw(task, 102))

    def test_distinct_bindings(self):
        self.assertNotEqual(replay.HERE, replay.SHARED)
        self.assertNotEqual(
            (replay.HERE / "commitments.json").read_bytes(),
            (replay.SHARED / "commitments.json").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
