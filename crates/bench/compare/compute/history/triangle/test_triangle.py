"""Synthetic controls without a worker or archived observations."""

import unittest

import design_triangle as t
import tables
from clocks import PAYLOAD, traffic
from evidence import f32
from inspect_triangle import dates, stream


class Triangle(unittest.TestCase):
    def test_horizon_independent_clocks(self):
        path = [(float(t),) for t in range(672)]
        for end in (252, 253, 258, 279, 330, 335, 504, 671):
            for name, target in (
                ("Triangle", 2 * end / 3),
                ("Copy", 2 * (end - end % 14) / 3),
                ("Mean", end / 2),
                ("precision", 2 * end / 3),
            ):
                (measured,) = stream(path[: end + 1], name)
                self.assertAlmostEqual(measured, target, delta=0.002)
        self.assertEqual(stream([(1.0,), (0.0,), (0.0,)], "precision"), (f32(1 / 6),))
        self.assertEqual(traffic([13, 14, 27], 14), (2, 7 * PAYLOAD, 5 * PAYLOAD))

    def test_exact_remainders(self):
        for n in range(252, 672):
            self.assertEqual(sum(dates(n)), 6 * n)
            self.assertEqual(dates(n)[-1], n)
            self.assertEqual(dates(n), sorted(set(dates(n))))
        self.assertEqual(dates(258), [86, 108, 129, 151, 172, 193, 215, 236, 258])

    def test_draws(self):
        calls = []

        def draw(seed, counter):
            calls.append((seed, counter))
            return ((1 << 53) - 1 if counter < 2 else counter - 2) / (1 << 53)

        self.assertEqual(t.ends(12, draw), [252, 505])
        self.assertEqual(calls, [(12, 0), (12, 2), (12, 1), (12, 3)])
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 448)
        self.assertEqual(len({x for _, _, job in jobs for x in job["seeds"]}), 448 * 4)
        self.assertEqual(
            [job["ends"] for _, _, job in jobs if job["witness"]],
            [[330, 590], [270, 530]],
        )

    def test_ranks(self):
        ranks = t.ranks()
        self.assertEqual(
            [row["Point"] for row in ranks.values()], ["Last", "read7", "read6", "Last"]
        )
        self.assertEqual(
            [row["Best"] for row in ranks.values()], ["ema25", "swa5", "swa5", "ema25"]
        )

    def test_screen(self):
        self.assertFalse(tables.clears([0.2] * 112 + [0.0] * 112, 0))
        self.assertFalse(tables.clears([-0.0005] * 224, -0.0005))
        self.assertTrue(tables.clears([0.0] * 224, -0.0005))
        cells = {}
        for task in t.TASKS:
            for i, stop in enumerate(t.STOPS):
                cells[task, stop] = []
                for j in range(224):
                    values = dict.fromkeys((*t.ARMS, "Best", "Point"), 0.0)
                    values["Triangle"] = -0.025 if i <= j < i + 2 else 0.01
                    cells[task, stop].append((252 + j % 84, values))
        rows = tables.contrasts(cells)
        self.assertEqual(
            rows["summary.tsv"].splitlines()[1].split()[-3:], ["1", "1", "1"]
        )
        self.assertEqual(rows["joint.tsv"].splitlines()[1].split()[-2:], ["3", "1"])
        cells["recovery", "early"][3][1]["Triangle"] = -0.025
        row = tables.contrasts(cells)["summary.tsv"].splitlines()[1]
        self.assertEqual(row.split()[-3:], ["1", "0", "0"])


if __name__ == "__main__":
    unittest.main()
