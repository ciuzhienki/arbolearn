"""Offline protocol tests. Neither search data nor model archives are required."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agreement_data import Decision, Sample
from compare import Effect, Report, contrast, critical, matrix, select
from jobs import METHODS, SHARDS, Job, Unit, number, opening, units
from review import inventory


def sample(index, flips):
    # Gaps of 1/16 on every changed start in this market.
    menu = [{0: 0.0, 1: 1 / 16} for _ in range(8)]
    plays = {}
    for j in Unit("S", index, bytes(16)).jobs():
        changes = j.method == "Pair.T2" and j.slot < flips
        a = int(changes)
        p = Decision(j, a, j.budget, 1, 0, 3, 3, j.budget // 2, 25)
        plays[(j.slot, j.prior, j.rich, j.budget), j.method] = p
    return Sample("S", index, index, 1, 120, 1, 1, "", menu, plays)


class Agreement(unittest.TestCase):
    def test_schedule(self):
        salt = bytes(16)
        group = [u for i in range(SHARDS) for u in units(salt, "GS", i)]
        self.assertEqual(len({u.origin for u in group}), 216)
        self.assertEqual(sum(len(u.slots) * 8 * 13 for u in group), 39936)
        for u in group[:1] + group[-1:]:
            jobs = list(u.jobs())
            self.assertEqual(set(METHODS[u.family]), {j.method for j in jobs[:13]})
            self.assertEqual(
                {number(salt, u.origin + "/0")}, {j.seed for j in jobs[:104]}
            )
        with self.assertRaises(ValueError):
            opening("development", salt.hex())

    def test_cluster_before_spread_and_count_ties(self):
        group = [sample(0, 0), sample(1, 4)]
        self.assertEqual(
            select(group), {"Mean": "T16", "Pair": "T2", "Middle": "T16", "Mix": "T16"}
        )
        e, detail, worst, best = contrast(group, "Pair.T2", "Mean.T16", 0, True)
        self.assertAlmostEqual(e.gain, 1 / 64)
        self.assertAlmostEqual(e.se, 1 / 64)
        self.assertEqual((detail[3], *detail[11:16]), (128, 32, 32, 0, 32, 0))
        self.assertEqual((worst[0], best[0]), (0.0, 1 / 16))
        self.assertEqual(matrix(group, "Pair.T2", 64)[5:9], (16, 128, 64, 64))
        reverse = contrast(group, "Mean.T16", "Pair.T2", 256, True)[0]
        self.assertTrue(reverse.unsafe)
        with self.assertRaises(ValueError):
            Report().score("screen", group)

    def test_bounds(self):
        a = Effect(0.0025, 0.00249, False, False)
        self.assertTrue(a.screen(Effect(-0.0025, 0, False, False)))
        for other in [Effect(-0.00251, 0, False, False), Effect(-1.0, 0, True, True)]:
            self.assertFalse(a.screen(other))
        for bad in [
            Effect(0.003, 0.003, False, False),
            Effect(1, 0, True, False),
            Effect(1, 0, False, True),
        ]:
            self.assertFalse(bad.screen(a))

    def test_critical_values(self):
        # Student with one or two degrees of freedom has an elementary CDF.
        self.assertAlmostEqual(critical(1), 1 / math.tan(math.pi / 160), places=10)
        x = critical(2)
        self.assertAlmostEqual(x / math.sqrt(2 + x * x), 1 - 0.05 / 4, places=12)
        self.assertGreater(critical(15), critical(127))

    def test_support(self):
        j = Job(0, 5, 1, 1, 64, "Mean.T2")
        Decision(j, 0, 64, 8, 0, 3, 3, 32, 20).check({0, 1}, True)
        for p in [
            Decision(j, 0, 64, 8, 0, 3, 3, 31, 20),
            Decision(j, 1, 64, 8, 0, 3, 1, 64, 20),
            Decision(j, 0, 64, 8, 1, 3, 3, 32, 20),
        ]:
            with self.assertRaises(ValueError):
                p.check({0, 1}, True)

    def test_closed_inventory(self):
        with TemporaryDirectory() as root:
            p = Path(root)
            (p / "a").write_bytes(b"a")
            recorded = inventory(p, {"a"})
            with self.assertRaises(ValueError):
                inventory(p, {"a", "b"})
            with self.assertRaises(ValueError):
                inventory(p, set())
            (p / "a").write_bytes(b"b")
            self.assertNotEqual(inventory(p, {"a"}), recorded)


if __name__ == "__main__":
    unittest.main()
