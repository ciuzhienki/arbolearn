"""Check the compact exchange and the delivery ratios on synthetic inputs."""

import unittest
from collections import defaultdict
from itertools import permutations

from audit import pairs
from service import METHODS, PATHS, PacketSet, encode

# isort: split
from packets import WIDTH, boundaries, stress


def as_ints(values):
    return memoryview(values).cast("B").cast("i")


class Exchange(unittest.TestCase):
    def test_preserve_all_tickets_and_reply_signs(self):
        rows = [stress()[0], stress()[1], list(boundaries())[3]]
        data = encode(rows)
        plan, reply = map(as_ints, (data["plan"], data["reply"]))
        for i, row in enumerate(rows):
            pos, at = plan[2 * i : 2 * i + 2]
            length, *counts = plan[pos : pos + 5]
            pos += 5
            self.assertEqual(plan[pos : pos + length].tolist(), sorted(row.answers))
            for j, action in enumerate(sorted(row.answers), at):
                self.assertEqual(tuple(reply[2 * j : 2 * j + 2]), row.answers[action])
            pos += length
            for n, expected in zip(counts, row.lists, strict=True):
                self.assertEqual(tuple(plan[pos : pos + n]), expected)
                pos += n
        self.assertEqual(len(data["state"]), len(rows) * (2 + 2 * WIDTH))

    def test_mixed_host_fallback_and_stale_scores(self):
        req = PacketSet("test", list(boundaries()), {})
        self.assertEqual(req.batch.indices, [0, 1, 3])
        self.assertNotEqual(
            req.input["changed"].tobytes(), req.input["reply"].tobytes()
        )
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            req.verify("sim", 2, False, req.batch.data, req.batch.poison())

    def test_ratio_per_order_and_path(self):
        record = {
            "input": {"batch": 256},
            "times": [],
            "outputs": {"gpu_fixed_step": "a", "gpu_new_step": "b"},
        }
        for k, order in enumerate(permutations(METHODS)):
            for method in order:
                for j in range(4):
                    path = PATHS[(j + k + 9) % 4]
                    speed = (60, 30, 18) if k % 2 else (30, 80, 24)
                    start = 1000 * (len(record["times"]) + 1)
                    trace = {
                        "warm_ns": [12] if method == "gpu" else 12,
                        "group_ns": 100,
                        "event_ns": 80,
                        "start_ns": start,
                        "end_ns": start + 800,
                        "wall_ns": [speed[METHODS.index(method)]] * 5,
                        "measured_ns": start + 100,
                        "finish_ns": start + 600,
                        "events_ns": start + 700,
                        "warm_digest": "b" if path == "reuse" else "a",
                    }
                    record["times"].append([k, method, path, trace])

        def evaluate():
            return pairs(record, METHODS, 9, defaultdict(list), defaultdict(list), [])

        self.assertEqual(evaluate(), [0.7] * 4)
        record["times"][0][2] = "other"
        with self.assertRaisesRegex(ValueError, "order"):
            evaluate()


if __name__ == "__main__":
    unittest.main()
