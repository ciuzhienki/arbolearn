"""Exercise the timing comparisons and archive checks without a GPU or records."""

import unittest
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from packets import HIGH, LOW, OUTPUT
from review import overflow, read_tensors, timing


def record():
    controls = ("row", "fold", "warp")
    phases = ["target", "step", "transfer"]
    out = {
        "answers": {m + "_" + p: "ok" for m in controls for p in phases[:2]},
        "host": {
            p: {"wall_ns": [4] * 5, "warm_ns": 4, "group_ns": 12} for p in phases[:2]
        },
        "copies": {"up_ns": [7] * 5, "down_ns": [8] * 5},
        "times": [],
    }
    for k, order in enumerate(permutations(controls)):
        for m in order:
            for path in phases:
                a = 1 + 1000 * len(out["times"])
                times = (40, 20, 15) if k % 2 == 0 else (20, 40, 17)
                v = times[controls.index(m)]
                trace = {
                    "start_ns": a,
                    "measured_ns": a + 100,
                    "finish_ns": a + 500,
                    "events_ns": a + 600,
                    "end_ns": a + 600 + 3 * v,
                    "group_ns": 3 * v,
                    "event_ns": 3 * v,
                    "warm_ns": [v],
                    "warm_digest": "ok",
                    "wall_ns": [v] * 4 + [90],
                }
                out["times"].append([k, m, path, trace])
        phases = phases[1:] + phases[:1]
    return out


class Review(unittest.TestCase):
    def test_pairs_use_the_faster_control_in_each_order(self):
        self.assertEqual(timing(record(), "x", defaultdict(list), []), [0.8] * 3)

    def test_missing_reordered_or_changed(self):
        bad = record()
        bad["times"].pop()
        with self.assertRaisesRegex(ValueError, "timing order"):
            timing(bad, "x", defaultdict(list), [])
        for field, value in (("wall_ns", [1]), ("warm_digest", "other"), ("end_ns", 1)):
            bad = record()
            bad["times"][-1][3][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing(bad, "x", defaultdict(list), [])

    def test_corrupt_tensor(self):
        data = bytes(OUTPUT * 8)
        sizes = {sha256(data).hexdigest(): len(data)}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bytes"
            path.write_bytes(data)
            self.assertEqual(len(read_tensors(path, sizes)), 1)
            for blob in (data[:-1], data + b"a", b"a" + data[1:]):
                path.write_bytes(blob)
                with self.assertRaises(ValueError):
                    read_tensors(path, sizes)

    def test_tail_probability(self):
        p = LOW / HIGH
        states = [1.0, 0.0, 0.0, 0.0]
        for _ in range(256):
            states = [
                (1 - p) * x + (p * states[i - 1] if i else 0)
                for i, x in enumerate(states)
            ]
        self.assertAlmostEqual(overflow(True, 1) / sum(states), 1.0, places=12)
        self.assertLess(overflow(True, 256), 2e-10)
        self.assertGreater(overflow(False, 256), 0.08)


if __name__ == "__main__":
    unittest.main()
