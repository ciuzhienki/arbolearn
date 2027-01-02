"""Synthetic arithmetic and negative controls. No recordings or GPU required."""

import math
import unittest
from types import SimpleNamespace

from analysis import paired
from costs import launches, workspace
from monitor import checked_samples
from records import decode, root
from records import paired as times
from review import verify
from workload import HERE, PANELS, commitment, load, workloads


class ScheduleTest(unittest.TestCase):
    def test_seeds(self):
        keys = load(HERE / "reveals.json")
        cells = workloads(keys)
        self.assertEqual(len(cells), 24)
        self.assertEqual(len({r[-1] for r in cells.values()}), 4)
        self.assertEqual(sum(r[2] for r in cells.values()), 8712)
        with self.assertRaises(ValueError):
            commitment(dict.fromkeys(PANELS, "01" * 32))
        with self.assertRaises(ValueError):
            workloads({**keys, "a": "ab" * 32})

    def test_order(self):
        def rows(passes):
            data = iter(
                [g, p, j, i, 100 + i]
                for g in range(2)
                for p, order in enumerate(passes)
                for j, i in enumerate(order)
            )
            return lambda *_: next(data)

        self.assertEqual(times(rows([[0, 1], [1, 0]]), 1, 2), {0: [200], 1: [202]})
        for second in ([0, 1], [1, 1], [2, 0]):
            with self.assertRaises(ValueError):
                times(rows([[0, 1], second]), 1, 2)
        with self.assertRaises(ValueError):
            decode(b"", {"one": (32, 128, 1, 0)})

    def test_gate(self):
        def panel(k):
            return SimpleNamespace(
                pairs={1: [100] * 16, 2: [k] * 16, 3: [90] * 16},
                actions={1: [3], 2: [3], 3: [3]},
                errors=[0.0] * 3,
                flips={1: (0, 0), 2: (0, 0), 3: (0, 0)},
            )

        a, b = panel(64), panel(84)
        w, block = paired(4, 32, 1, [a, b])
        self.assertEqual(w[6:9], (0.74, 0.64, 0.84))
        self.assertEqual((w[-1], block[-1]), (1, 0))
        a.flips[1] = (1, 0)
        self.assertEqual(next(paired(4, 32, 1, [a, b]))[-1], 0)
        self.assertLess(48 * sum(math.comb(32, i) for i in range(7)) / 2**32, 0.013)

    def test_payload(self):
        self.assertEqual(
            [launches(i, 5) for i in range(11)], [2, 2, 13, 2, 3, 3, 1, 1, 12, 1, 2]
        )
        payload = [workspace(32, 128, 1024, i) for i in (0, 10, 1, 4, 5)]
        self.assertEqual(
            [m + s for m, _, s, _ in payload],
            [66814940, 66749404, 9339404, 4698636, 4567564],
        )
        self.assertEqual([p[3] for p in payload], [4096] * 5)

    def test_support(self):
        good = [
            "0",
            "0",
            "8",
            "1,3,2,1",
            "2,1,1,2,3,2",
            "2",
            "0.25",
            "0,16,16,0",
            "0,0.4,0.6,0",
            "0.25",
            "0.25",
            "1",
        ]
        root(good, 0, 4, 32, 5)
        for index, value in [
            (1, "2352"),
            (4, "2,2,1,2,3,2"),
            (6, "nan"),
            (7, "1,15,16,0"),
            (8, "0,0.3,0.6,0"),
        ]:
            row = good.copy()
            row[index] = value
            with self.assertRaises(ValueError):
                root(row, 0, 4, 32, 5)

    def test_sensor_window(self):
        samples = [[i * 100_000_000, "75, 123, 45, 678"] for i in range(32)]
        _, measured, stable = checked_samples(
            {"samples": samples}, 200_000_000, 2_800_000_000
        )
        self.assertEqual((len(measured), len(stable)), (27, 17))
        with self.assertRaises(ValueError):
            checked_samples({"samples": samples[:12]}, 200_000_000, 2_800_000_000)

    def test_missing(self):
        with self.assertRaises((ValueError, OSError)):
            verify(HERE / "no-records")


if __name__ == "__main__":
    unittest.main()
