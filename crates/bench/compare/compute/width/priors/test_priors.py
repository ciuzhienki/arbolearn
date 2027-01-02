"""Exercise the gate, matching, correction, and budget checks without experiment data."""

import csv
import math
import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import design
import review
from audit import Decision, decision
from choose import Gate, candidates, choose, shortlist
from oracle import Root
from records import Sample, profile, round_positive, signals, verify_decision, winners


def sample(task="contracts", budget=32, depth=0):
    features = [{"entropy": i, "overlap": 1} for i in range(8)]
    root = SimpleNamespace(best=1.0, truth=(1.0, 0.0), state=0, span=1.0, optimal=1)
    options = {}
    for k in design.widths(task):
        mask = (1 << k) - 1
        options[k] = [
            Decision(int(k != (2 if i < 3 else 3)), mask, mask, budget, budget, 1, None)
            for i in range(8)
        ]
    return Sample(task, 0, budget, depth, [root] * 8, features, options)


class Priors(unittest.TestCase):
    def test_historical_controls_and_seed_separation(self):
        self.assertEqual(
            winners(),
            {
                ("contracts", 32): ("puct04", 8, 0),
                ("contracts", 128): ("puct04", 2, 0),
                ("stock", 32): ("puct125", 2, 4),
                ("stock", 128): ("puct04", 2, 0),
            },
        )
        salts = {p: design.digest(p.encode()) for p in design.PANELS}
        seeds = {s for p in design.PANELS for _, _, s in design.jobs(salts, p)}
        self.assertEqual(len(seeds), 4352)
        salts["blind-b"] = salts["blind-a"]
        with self.assertRaisesRegex(ValueError, "panel keys"):
            design.registration(salts, "0" * 64)

    def test_mean_menu_signals_and_charges(self):
        q = (0.0, 1.0, 2.0, 3.0)
        root = Root(0, q, q, (10.0, 0.0, 0.0, 0.0))
        self.assertNotEqual(root.masks[True, 2], root.masks[False, 2])
        self.assertEqual(signals(root), signals(Root(0, q, root.r, root.q)))
        zero = (0.0,) * 4
        self.assertEqual(
            signals(Root(0, q, zero, zero)), {"overlap": 4, "entropy": 1386294}
        )
        method = "mean-puct04-2-0"
        self.assertEqual(profile(3, 32), [14, 13, 5])
        self.assertEqual(profile(8, 128), [39, 39, 15, 15, 5, 5, 5, 5])
        with self.assertRaisesRegex(ValueError, "halving quotas"):
            verify_decision("puct04,0,3,9,1,32,3,31,0,0,1", method, 32, root)
        with self.assertRaisesRegex(ValueError, "visit leader"):
            verify_decision(
                "puct04,0,3,15,1,32,3,12,12,4,4", "mean-puct04-4-0", 32, root
            )
        decision("puct04,0,0,9,1,32,3,16,0,0,16", method, 32, root, True)
        with self.assertRaisesRegex(ValueError, "forecast menu"):
            decision("puct04,0,2,12,1,32,3,0,0,16,16", method, 32, root, True)
        with self.assertRaisesRegex(ValueError, "lost recurrent"):
            decision("puct04,0,0,9,1,31,3,16,0,0,16", method, 32, root, True)
        with self.assertRaisesRegex(ValueError, "depth exceeded"):
            decision(
                "puct125,4,0,9,1,31,5,16,0,0,16", "mean-puct125-2-4", 32, root, True
            )

    def test_half_steps(self):
        for value in (0.5, 2400000.5):
            self.assertEqual(round_positive(math.nextafter(value, 0)), int(value))
            self.assertEqual(round_positive(value), int(value) + 1)

    def test_splits_selection_and_shift(self):
        data = sample()
        rules = candidates("contracts", "entropy", [data])
        self.assertEqual(len(rules), 84)
        self.assertEqual({r.threshold for r in rules}, {2, 4})
        constants = candidates("contracts", "overlap", [data])
        self.assertEqual(len(constants), 7)
        self.assertTrue(all(r.low == r.high for r in constants))
        key = "contracts", 32
        finalists = shortlist({key: [data]})
        self.assertEqual(len(finalists[key]), 4)
        choices, _ = choose(finalists, {key: [data]})
        self.assertEqual(choices[key]["adaptive"], Gate("entropy", 2, 2, 3))
        self.assertEqual(choices[key]["fixed"].low, 3)
        plans = review.schedules(data, choices[key])
        self.assertEqual(plans["adaptive"], [2] * 3 + [3] * 5)
        self.assertEqual(plans["shift"], [2] * 2 + [3] * 5 + [2])
        self.assertEqual(Counter(plans["adaptive"]), Counter(plans["shift"]))
        self.assertEqual(plans["original"], [8] * 8)

    def test_decisions_are_paired_inside_each_pool(self):
        results = review.Results()
        adaptive = Gate("entropy", 2, 2, 3)
        fixed = Gate("fixed", 0, 3, 3)
        all_policies = {}
        for task, budget in winners():
            key = task, budget
            policies = {
                key: {
                    "fixed": fixed,
                    "entropy": adaptive,
                    "overlap": fixed,
                    "adaptive": adaptive,
                }
            }
            all_policies.update(policies)
            for panel in review.BLIND:
                for i in range(3):
                    data = sample(task, budget, winners()[key][2])
                    if i == 0:
                        data.searches[3] = data.searches[2]
                    results.add(panel, data, policies)
                    if data.depth:
                        results.add(panel, replace(data, depth=0), policies)
        with patch.dict(design.PANELS, {"blind-a": 3, "blind-b": 3}):
            tests, settings = results.comparisons(all_policies)
            rows = list(csv.DictReader(tests.splitlines(), delimiter="\t"))
            self.assertEqual(len(settings.splitlines()), 5)
        self.assertEqual(len(rows), 25)
        self.assertEqual(sum(int(r["primary"]) for r in rows), 12)
        for row in rows:
            self.assertEqual(int(row["pools"]), 6)
            self.assertEqual(sum(int(row[k]) for k in ("wins", "ties", "losses")), 48)
            self.assertEqual(row["matched"], "6")
            if row["policy"] == "adaptive" and row["control"] == "fixed":
                self.assertAlmostEqual(float(row["delta"]), -0.25)
                self.assertEqual(row["wins"], "12")
            if row["primary"] == "0":
                self.assertEqual(row["holm"], "-")
        self.assertEqual(len(results.matrix().splitlines()), 196)


if __name__ == "__main__":
    unittest.main()
