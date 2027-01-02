"""No archive, trained weights, device, or provider required."""

import copy
import unittest

from analyze import errors, sign, summary, timing
from experiment import PANELS, schedule
from receipts import (
    ENDPOINT,
    LITERAL,
    MODES,
    PLANNER,
    compare_replay,
    measured,
    read,
    validate,
)


def example():
    rows = []
    for pair in range(2):
        for reverse in range(2):
            order = MODES[::-1] if reverse else MODES
            for pos, name in enumerate(order):
                rows.append(
                    list(
                        map(
                            str,
                            (
                                pair,
                                reverse,
                                pos,
                                name,
                                7 + pair,
                                1,
                                int(name in PLANNER),
                                int(name != "Cache"),
                                int(name != "Cache"),
                                4 if name in ENDPOINT | LITERAL else 0,
                                4 if name in ENDPOINT | LITERAL else 0,
                                "0123456789abcdef",
                                0,
                                0,
                                0,
                                int(name == "Cache"),
                                10000 if not pair else 90 if reverse else 30,
                            ),
                        )
                    )
                )
    return {
        "job": ["validation", 0, "boards", [3, 1, 1, 7, 8]],
        "slots": 1,
        "minimum": 1,
        "tv": 0,
        "gap": 0,
        "prepare": 3,
        "rows": rows,
    }


class TestSummary(unittest.TestCase):
    def test_schedule(self):
        keys = {p: bytes([i]) * 32 for i, p in enumerate(PANELS)}
        items = list(schedule(keys))
        self.assertEqual(len(items), 196)
        for j in range(0, len(items), 4):
            group = {name: args for _, _, name, args in items[j : j + 4]}
            self.assertEqual(group["online"], group["lookup"])
            self.assertEqual(len({v[0] for v in group.values()}), 1)
            self.assertEqual(len({v[-1] for v in group.values()}), 3)
        with self.assertRaisesRegex(ValueError, "map reused"):
            list(schedule(dict.fromkeys(PANELS, b"x" * 32)))

    def test_pair(self):
        job = example()
        phase = read(job, job["job"][-1])
        value = measured(phase)
        self.assertEqual(value["Direct"]["time"], 120)
        self.assertEqual(value["Direct"]["rows"], 1)
        self.assertEqual(value["Cache"]["setup"], 2)
        self.assertEqual(summary([value], "Cache")[10:14], (60, 60, 1, 61))
        self.assertEqual(summary([value], "Direct")[0], 1)
        self.assertRaisesRegex(ValueError, "missing jobs", validate, [], [job["job"]])

    def test_damage(self):
        for index, field, value in (
            (0, 0, "1"),
            (5, 3, "Direct"),
            (6, 4, "99"),
            (22, 6, "0"),
            (1, 8, "2"),
            (0, 9, "3"),
            (0, 11, "0000000000000000"),
            (21, 12, "nan"),
            (7, 13, "1"),
            (9, 15, "0"),
            (35, 16, "0"),
        ):
            with self.subTest(index=index, field=field):
                job = example()
                job["rows"][index][field] = value
                self.assertRaises(ValueError, read, job, job["job"][-1])
        job = example()
        job["rows"].pop()
        self.assertRaises(ValueError, read, job, job["job"][-1])

    def test_replay(self):
        job = example()
        new = copy.deepcopy(job)
        new["prepare"] += 1
        new["rows"][0][-1] = "1"
        compare_replay([job], [new])
        new["rows"][0][11] = "1111111111111111"
        self.assertRaisesRegex(
            ValueError, "replay mismatch", compare_replay, [job], [new]
        )

    def test_gates(self):
        def pairs(k):
            return [
                {"A": {"time": 84 if i < k else 85}, "B": {"time": 100}}
                for i in range(24)
            ]

        self.assertLessEqual(sign(19), 0.05)
        self.assertGreater(sign(18), 0.05)
        self.assertEqual(sign(24), 12 / (1 << 24))
        t = timing(pairs(19), "A", "B", 0.85)
        self.assertEqual(t[1:7], (19, sign(19), 1, 0.84, 0.84, 0.85))
        self.assertAlmostEqual(t[7], (19 * 84 + 5 * 85) / 2400)
        self.assertEqual(t[-1], 19)
        self.assertEqual(timing(pairs(18), "A", "B", 0.85)[3], 0)

    def test_increase(self):
        def run(a, b):
            pair = {"A": {"loss": a, "n": 2}, "B": {"loss": b, "n": 2}}
            return errors([pair] * 24, "A", "B")

        self.assertEqual(run(1, 0.5)[2:7], (2, 0.25, 0.25, 0.25, 1))
        self.assertEqual(run(1, 0)[6], 0)
        self.assertEqual(run(1.1, 1)[6], 0)


if __name__ == "__main__":
    unittest.main()
