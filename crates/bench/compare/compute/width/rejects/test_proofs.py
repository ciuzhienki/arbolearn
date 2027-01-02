"""Synthetic checks for full and proof-shortened visits."""

import unittest
from types import SimpleNamespace

import observe


def records():
    unit = SimpleNamespace(labels={0: 1, 1: 0, 2: 1, 3: 0}, plays={})
    for name in ("T4", "W4"):
        unit.plays[0, 0, 64, name] = SimpleNamespace(
            visits=64, peak=25, action=0, admitted=15, tried=15
        )
    return unit


class ProofTests(unittest.TestCase):
    def test_early(self):
        unit = records()
        row = unit.plays[0, 0, 64, "W4"]
        row.visits = 39
        row.peak = 19
        row.tried = 7
        for task in "GD":
            stops, profiles = observe.visit_tables({task: [unit]})
            self.assertEqual(stops[-1], (task, "W4", 64, 1, 1, 25))
            self.assertEqual(profiles[0][-5:], (1, 19, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "unverified early"):
            observe.visit_tables({"J": [unit]})
        row.action = 1
        with self.assertRaisesRegex(ValueError, "unverified early"):
            observe.visit_tables({"G": [unit]})

    def test_at_budget(self):
        unit = records()
        _, profiles = observe.visit_tables({"J": [unit]})
        self.assertEqual(profiles[0][-5:], (0, 25, 1, 0, 1))
        row = unit.plays[0, 0, 64, "W4"]
        row.peak += 1
        with self.assertRaisesRegex(ValueError, "scheduling"):
            observe.visit_tables({"J": [unit]})
        _, profiles = observe.visit_tables({"G": [unit]})
        self.assertEqual(profiles[0][-5:], (0, 26, 1, 0, 1))
        row.admitted = 7
        with self.assertRaisesRegex(ValueError, "admission"):
            observe.visit_tables({"G": [unit]})


if __name__ == "__main__":
    unittest.main()
