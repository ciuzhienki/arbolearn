"""Check the audit on tiny cases without old records or a compiler."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import assess


def sample(action=2, visits=32):
    result = SimpleNamespace(visits=visits, action=action)
    return SimpleNamespace(labels={1: 0, 2: 1}, plays={(0, 0, 64, "W16"): result})


class TestAudit(unittest.TestCase):
    def test_full_and_partial(self):
        units = [sample(), sample(1, 64)]
        rows = assess.early_stops({"D": units})
        self.assertEqual(rows, [("D", "W16", 64, 2, 1, 32)])

    def test_stops_require_optimal_play_and_game_proofs(self):
        for task, action in (("G", 1), ("D", 1), ("J", 2)):
            with self.assertRaisesRegex(ValueError, "early decision"):
                assess.early_stops({task: [sample(action)]})

    def test_reject_duplicate_seeds_before_payoff(self):
        batches = [[SimpleNamespace(seed=2, task="G")]]
        with (
            patch.object(assess, "previous", return_value={("G-seed", 2)}),
            self.assertRaisesRegex(ValueError, "instance seed"),
        ):
            assess.read("selection", batches, None, set())


if __name__ == "__main__":
    unittest.main()
