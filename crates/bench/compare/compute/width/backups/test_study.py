"""Small deterministic checks without a worker or measurements."""
# usage: python3 -BS test_study.py

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from read import Instance, Play, check, peak
from report import combine, contrast, interval, regret, select, stratified, t_limit
from review import inventory
from study import CASES, METHODS, Unit, delivery, labels_and_prior, script, world


def tiny():
    return Unit("R", 0, 77, 12, b"fixture", 0)


def static_instance():
    unit = tiny()
    labels = delivery(*world(unit.seed))
    plays = {}
    for p, v, b, m in unit.jobs():
        width = 4 if m.endswith("4") else 8
        mask = 2**width - 1
        if m == "Z":
            x = Play(3 if p else 5, 0, 1, 0, 0, 0, 0, "direct", 1)
        elif m in ("MC", "TC"):
            x = Play(0, 31, 32, 39, 255, 255, 8, "rows", 1, 31)
        else:
            x = Play(0, b, 30, 37, mask, mask, peak(width, b), "budget", 1)
        plays[p, v, b, m] = x
    return Instance(unit, labels, plays, 1, 1, 1)


class TestStudy(unittest.TestCase):
    def test_forward_reconstruction_and_extreme_forecasts(self):
        self.assertEqual(world(77), (17, (8, 10, 2, 0, 5, 10, 3, 8)))
        fixture = (
            "R|77|17|8,10,2,0,5,10,3,8|0:366,1:367,2:366,3:362,4:356,5:348,6:337,7:324"
        )
        seen = set()
        labels, prior = labels_and_prior(tiny(), fixture, seen)
        self.assertEqual((max(labels.values()), prior), (367, (5, 3)))
        with self.assertRaisesRegex(ValueError, "repeated"):
            labels_and_prior(tiny(), fixture, seen)
        with self.assertRaisesRegex(ValueError, "labels"):
            labels_and_prior(tiny(), fixture[:-1] + "5", set())
        self.assertEqual(delivery(8, (0,) * 8)[1], 216)

    def test_workload(self):
        jobs = list(tiny().jobs())
        self.assertEqual(peak(1, 32), 32)
        self.assertEqual(len(jobs), 160)
        self.assertEqual(len(set(jobs)), 160)
        self.assertEqual(len(script([tiny()]).splitlines()), 162)
        self.assertEqual(
            [peak(k, b) for k in (4, 8, 12) for b in (32, 128)], [12, 48, 11, 39, 8, 39]
        )

    def test_reject_broken_work_counts(self):
        instance = static_instance()
        check(instance, (5, 3))
        for key, delta in [
            ((0, 0, 128, "MC"), {"rows": 33}),
            ((0, 1, 128, "TC"), {"visits": 40}),
            ((1, 0, 128, "TC"), {"stop": "proof"}),
            ((1, 1, 32, "A16"), {"action": 5}),
            ((0, 1, 32, "M4"), {"peak": 11}),
            ((0, 1, 32, "W4"), {"admitted": 31}),
        ]:
            old = instance.plays[key]
            instance.plays[key] = replace(old, **delta)
            with self.assertRaises(ValueError):
                check(instance, (5, 3))
            instance.plays[key] = old

    def test_equal_vote_per_start_and_flat_menus(self):
        group = []
        for labels in ({0: 100, 1: 90, 2: 0}, {0: 0, 1: 1, 2: 0}, {0: 4, 1: 4, 2: 4}):
            plays = {
                (*case, m): SimpleNamespace(
                    action=int(m == "M4"), rows=1, moves=1, ns=1
                )
                for case in CASES
                for m in METHODS
            }
            group.append(Instance(tiny(), labels, plays, 1, 1, 1))
        self.assertEqual(select(group)["greedy"], "M4")
        self.assertEqual(select(group)["tracking"], "T16")
        self.assertEqual(regret(group[2], "M16"), 0)
        values, row, *_ = contrast(group, "M4", "M16", CASES)
        self.assertEqual(values, [-0.1, 1.0, 0.0])
        self.assertEqual(row[4], -3.0)
        self.assertAlmostEqual(row[5], 0.3)

    def test_independent_variance_and_correction(self):
        parts = [[1.0, -1.0], [-1.0, 1.0]]
        self.assertEqual(combine(parts), [0.0, 0.0])
        self.assertAlmostEqual(stratified(parts), 2**-0.5)
        self.assertEqual(interval(combine(parts), parts)[-1], "unclear")
        self.assertAlmostEqual(t_limit(3, 1), 3.182446305, places=8)
        self.assertAlmostEqual(t_limit(255), 2.891348792, places=8)

    def test_missing_archive_is_an_error(self):
        with (
            TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            inventory(Path(folder), {"a-0": []})


if __name__ == "__main__":
    unittest.main()
