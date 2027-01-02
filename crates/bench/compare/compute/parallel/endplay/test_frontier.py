"""Keep elapsed time and regret populations visible on small, paired examples."""

import unittest
from fractions import Fraction

import telemetry


class Example:
    def __init__(self, name, size, times, losses):
        self.name, self.budget, self.size = name, 32, size
        self.cell = (name, 32)
        self.ns, self.losses = times, losses

    def times(self, tag=None):
        return self.ns

    def outcomes(self):
        return self.losses


class Frontier(unittest.TestCase):
    def test_latency_and_decision_populations(self):
        examples = [
            Example("Z", 1, [1, 1, 10], [0, 0, 1]),
            Example("A", 1, [2, 10, 11], [0, 0, 0]),
            Example("Z", 32, [12], [0, 0, 1] + [0] * 29),
            Example("A", 32, [23], [0, 0, 0] + [1] * 29),
        ]
        table = {(*x.cell, x.size): x for x in examples}
        rows = telemetry.frontier("example", table)
        single = next(r for r in rows if r["method"] == "A" and r["batch"] == 1)
        self.assertEqual((single["timed_roots"], single["quality_roots"]), (3, 32))
        self.assertEqual(single["at_quality"], "Z/32")
        self.assertEqual(single["timed_set_at_quality"], "A/32")
        self.assertEqual(single["relative_cost"], 0.1)
        self.assertEqual(single["paired_cost"], Fraction(1, 2))
        pairs = next(r for r in rows if r["method"] == "A" and r["batch"] == 32)
        self.assertEqual(pairs["timed_set_at_quality"], "Z/32")
        self.assertAlmostEqual(pairs["relative_cost"], pairs["paired_cost"])


if __name__ == "__main__":
    unittest.main()
