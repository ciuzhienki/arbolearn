"""Small independent arithmetic and decision checks. No weights or records needed."""

import statistics as st
import unittest

import check
from matrix import clocks, effects, results, work
from report import accounting, table


class Screen(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(check.pair(1, 1, 1), (18, 2))
        for h in range(32):
            i, j = check.pair(0x4E4E0000, 0, h)
            self.assertTrue(0 <= i < 32 and 0 <= j < 32 and i != j)
            self.assertEqual({check.station(h, k) for k in range(32)}, set(range(32)))
        errors = [j - 3 for j in range(32)]
        losses = [(a - b) ** 2 / 4 for a in errors for b in errors if a != b]
        self.assertAlmostEqual(st.fmean(losses), 16 / 31 * st.pvariance(errors))

    def test_product(self):
        u = check.UNIT
        self.assertEqual(check.product(u // 2), 0)
        self.assertEqual(check.product(-u // 2 - 1), -1)
        self.assertEqual(check.product(u * u + (u * u >> 24)), u)
        self.assertEqual(check.product(u * u + (u * u >> 24) + 1), u + (u >> 23))

    def test_veto(self):
        events = [0] * 768
        zero = effects(events)
        self.assertTrue(zero[-1])
        self.assertEqual(zero[4], 0)
        self.assertGreater(zero[5], 0.11)
        events[0] = -6
        self.assertTrue(effects(events)[-1])
        events[0] = -7
        self.assertFalse(effects(events)[-1])
        events = [-4] + [0] * 31
        self.assertFalse(effects(events * 24)[-1])
        self.assertFalse(effects(events * 4 + [0] * 640)[-1])
        self.assertTrue(effects(events * 3 + [0] * 672)[-1])

    def test_work(self):
        self.assertEqual(work(1, "AN", 1, 0), [1, 32, 1024, 0, 0, 0, 32, 397312])
        self.assertEqual(work(32, "G", 5, 0), [5, 1024, 5120, 0, 0, 0, 5, 57600])
        self.assertEqual(work(32, "Lazy", 7, 9512), [7, 1024, 0, 7168, 224, 9512, 0, 0])
        self.assertEqual(work(32, "R", 5, 0), [5, 1024, 5120, 6144, 0, 0, 0, 0])

    def test_tables(self):
        def timing(ns):
            return [
                (size, method, 1, 0, ns if method == "G" else 100)
                for _ in range(24)
                for size in (1, 32)
                for method in check.METHODS
            ]

        self.assertFalse(clocks(timing(96))[2])
        self.assertTrue(clocks(timing(95))[2])
        rows = {
            m: [
                (
                    0,
                    0,
                    list(range(32)),
                    list(range(32)),
                    31 if m in ("G", "Full", "Lazy") else 30,
                )
            ]
            * 768
            for m in check.METHODS
        }
        tables = results(rows, timing(95), [])
        self.assertEqual(tables["decision"][1], (1, 1, 1, 1, 1))
        for rows in tables.values():
            table(rows)
        table(accounting(["examples 1", "M 2 3", "G 4 5", "load 1 2 3"]))

    def test_relaxation(self):
        game = check.Map(32, 0)
        bound, _, _ = check.solvers(game)
        for s in [0, 17, 532]:
            gain = game.row(s)[5]
            for a in range(32):
                self.assertGreaterEqual(
                    gain[a] + bound[32 * (s % 32) + a], game.q[s][a]
                )


if __name__ == "__main__":
    unittest.main()
