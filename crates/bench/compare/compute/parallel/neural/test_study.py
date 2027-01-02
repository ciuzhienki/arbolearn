"""Exercise measurement gates and workload accounting without neural recordings."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from formatting import gate, primary
from inputs import HERE, cells, load, profiles
from review import verify
from score import Cell, decode, launches, root


class Study(unittest.TestCase):
    def test_workload(self):
        reveal = load(HERE / "reveals.json")
        jobs = cells(reveal)
        self.assertEqual(len(jobs), 12)
        self.assertEqual({v[3] >> 24 for v in jobs.values()}, {0x72})
        self.assertEqual(sum(v[2] for v in jobs.values()), 4356)
        self.assertEqual(len(set(profiles(reveal))), 20)
        with self.assertRaises(ValueError):
            cells({**reveal, "a": reveal["b"]})
        with self.assertRaises(ValueError):
            decode(b"", jobs)

    def test_accounting(self):
        r = SimpleNamespace(
            params=(32, 128, 64, 0), count=8256, children=896, distinct=1920
        )
        self.assertEqual(
            [Cell.rows(r, i) for i in range(16)],
            [
                8256,
                8256,
                8256,
                1920,
                8192,
                0,
                2048,
                0,
                0,
                0,
                0,
                0,
                896,
                8192,
                8192,
                8192,
            ],
        )
        self.assertEqual(
            [launches(i, 128, 5) for i in range(8)], [131, 8, 3, 3, 3, 2, 1, 1]
        )

    def test_ties_and_support(self):
        y = "1" + ",0" * 31
        c = "32" + ",0" * 31
        flat = ",".join(["0"] * 32)
        fields = ["0", "1", "7", flat, "0,0,0,0,0,0,0,0", c, y, "0", "0", flat]
        self.assertEqual(root(fields, 0, 32)[0], 1)
        for index, value in (
            (4, "0,1,0,0,0,0,0,0"),
            (5, y),
            (6, flat),
            (9, flat.replace("0", "nan", 1)),
        ):
            bad = fields.copy()
            bad[index] = value
            with self.assertRaises(ValueError):
                root(bad, 0, 32)

    def test_no_rounding_inside_gate(self):
        def example(x):
            return SimpleNamespace(
                pairs={0: [100] * 16, 2: [x] * 16},
                actions={0: [2], 2: [2]},
                flips={0: (0, 0), 2: (0, 0)},
                errors={0: [0], 2: [0]},
            )

        trial = [example(80), example(89.999)]
        self.assertEqual(next(primary(32, 1, trial))[-1], 1)
        self.assertEqual(next(primary(32, 1, [trial[0], example(90)]))[-1], 0)
        trial[0].flips[2] = (1, 0)
        self.assertEqual(next(primary(32, 1, trial))[-1], 0)
        with self.assertRaises(ValueError):
            gate([1], [1])

    def test_incomplete_data(self):
        with (
            tempfile.TemporaryDirectory() as d,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            verify(Path(d))


if __name__ == "__main__":
    unittest.main()
