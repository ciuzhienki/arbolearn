"""CPU-only regression checks for the layout panel and its process accounting."""

import copy
import itertools
import json
import unittest
from collections import Counter

from report import orders, summarize
from summary import ARCHIVE


class Panels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = json.loads((ARCHIVE / "layouts/baseline.json").read_bytes())

    def test_every_arm_has_every_position(self):
        for arms in (["alias", "joined"], self.panel["design"]["arms"]):
            rows = list(orders(arms, 2))
            self.assertEqual(
                Counter(rows), Counter(list(itertools.permutations(arms)) * 2)
            )
            for pos in zip(*rows, strict=True):
                self.assertEqual(len(set(Counter(pos).values())), 1)
            self.assertEqual(rows, list(orders(arms, 2)))

    def test_reject_duplicate_arm_bad_repeats_and_unknown_layout(self):
        for arms, repeats in (
            (["rows", "rows"], 1),
            (["rows", "alias"], False),
            (["other", "alias"], 2),
        ):
            with self.assertRaises(ValueError):
                list(orders(arms, repeats))

    def test_replay_complete_panel(self):
        result = summarize(self.panel)
        self.assertEqual(result["jax4"]["changed_state_checks"], 0)
        self.assertEqual(result["jax4"]["trajectories"], 9)
        self.assertEqual(len(result["ratios"]), 3)
        self.assertGreater(
            result["arms"]["joined"]["updates_s"],
            result["arms"]["separate"]["updates_s"],
        )

    def test_missing_or_reordered_worker(self):
        for drop in (True, False):
            panel = copy.deepcopy(self.panel)
            if drop:
                panel["trials"].pop()
            else:
                pair = panel["trials"][0]
                panel["trials"][0] = dict(reversed(pair.items()))
            with self.assertRaises(ValueError):
                summarize(panel)

    def test_bad_evidence(self):
        for key, value in (
            ("timed", [1] * 63),
            ("warmup", [0] * 8),
            ("elapsed_ns", 1),
            ("ok", False),
            ("maxrss_kib", -1),
            ("peak_weight", float("nan")),
            ("trajectory", "X" * 64),
            ("policy", {}),
        ):
            with self.subTest(field=key):
                panel = copy.deepcopy(self.panel)
                panel["trials"][1]["jax4"][key] = value
                with self.assertRaises(ValueError):
                    summarize(panel)

    def test_policy_comparison_requires_consistent_returns(self):
        panel = copy.deepcopy(self.panel)
        panel["trials"][0]["jax4"]["policy"]["online"]["rust"]["mean"] += 1
        with self.assertRaises(ValueError):
            summarize(panel)


if __name__ == "__main__":
    unittest.main()
