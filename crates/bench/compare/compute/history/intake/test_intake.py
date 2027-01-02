"""Synthetic checks of admissions, schedule pairing, selection, and failure reporting."""

import csv
import itertools
import math
import struct
import tempfile
import unittest
from pathlib import Path

import decisions as c
import intake_data as d
import intake_details as details
import intake_results as r
import review_intake


def cases():
    """A constant six-copy suffix beats the restart despite a positive gain against nine."""
    keys = set(itertools.chain.from_iterable((*r.PRIMARY, *r.EXTRA)))
    for family, v, t, sign, schedule, index in itertools.product(
        d.FAMILIES, d.MASKS, d.BUDGETS, d.SIGNS, d.SCHEDULE, range(2)
    ):
        early = schedule == "early"
        values = dict.fromkeys(keys, (0.0, 0.0))
        values["U6"] = (0.0008 if early else 0.0012, 0.0)
        values["D"] = values["U6"]
        values["R"] = values["U9"] if early else values["U6"]
        values["X"] = values["U6"] if early else values["U9"]
        yield c.Case((family, v, t), index, sign, schedule, values)


def parse(text):
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


class Tests(unittest.TestCase):
    def test_separation(self):
        self.assertTrue(set(d.NEW).isdisjoint(d.e.MIDPOINTS))
        for job in d.jobs("debug", "unit", 2):
            self.assertTrue(set(d.NEW).isdisjoint((*job.xs, 0.5)))
            self.assertEqual(job.law(job.xs), job.law(job.xs, 1))
            minus, plus, base = [job.law(d.NEW, s) for s in d.SIGNS]
            for a, b, z in zip(minus, plus, base, strict=True):
                self.assertEqual(z[0], (a[0] + b[0]) / 2)
                self.assertTrue(0.05 < z[0] < 0.98)
            self.assertEqual(len(job.packet()), 78 + 24 * 162)

    def test_probe_order(self):
        job = next(d.jobs("debug", "order", 1))
        for t, schedule, key in itertools.product(
            d.BUDGETS, d.SCHEDULE, (*d.PROBE, "replay")
        ):
            rows = list(struct.iter_unpack("<BH", d.trace(job, t, schedule, key)))
            probes = [j for j, (tag, _) in enumerate(rows, 1) if tag != 255]
            self.assertEqual(probes[0], t - (249 if schedule == "early" else 166))
            self.assertEqual(probes[-1], t)
            self.assertEqual([i for tag, i in rows if tag == 255], list(range(t - 84)))
            tag = (
                254
                if key == "replay"
                else 6 * job.xs.index(job.extra)
                if key == "anchor"
                else 126
            )
            self.assertEqual(
                [i for origin, i in rows if origin == tag], list(range(84))
            )
            self.assertEqual(
                sum(i <= t - 224 for i in probes), 9 if schedule == "early" else 0
            )

    def test_freeze_and_ties(self):
        cell = ("load", 1, 336)
        tuning = []
        for schedule, sign in itertools.product(d.SCHEDULE, d.SIGNS):
            index = 3 if schedule == "early" else 18
            scores = {
                name: tuple((float(i == (index if sign else 1)), i) for i in range(19))
                for name in "DABYI"
            }
            scores["H"] = scores["I"][:4]
            tuning.append(c.Condition(cell, 0, sign, schedule, scores, {}, ()))
        fixed, _ = c.tune(tuning)
        self.assertEqual(fixed[cell, "K", "both"], 3)
        self.assertEqual(fixed[cell, "D", "late"], 18)
        self.assertEqual(fixed[cell, "single", "both"], 18)
        self.assertEqual(fixed[cell, "I7", "both"], 3)
        estimates = [0.0] * 19
        estimates[0] = 1e-11
        choices = c.choose(cell, "late", {"I": estimates, "Y": estimates}, fixed)
        self.assertEqual(choices["I"], ("I", 3))
        self.assertEqual(choices["Y"], ("Y", 18))
        self.assertEqual(choices["R"], ("D", 8))
        self.assertEqual(choices["X"], ("D", 0))
        estimates[9] = 1.0
        self.assertEqual(
            c.choose(cell, "early", {"I": estimates, "Y": estimates}, fixed)["I"],
            ("I", 9),
        )

    def test_component_veto(self):
        data = list(cases())
        result = r.summarize(data, 2)
        gates = {
            (x["first"], x["second"], x["scope"]): x["pass"]
            for x in parse(result["decision.tsv"])
        }
        self.assertEqual(gates["R", "K", "lower"], "1")
        self.assertEqual(gates["R", "U6", "lower"], "0")
        self.assertEqual(gates["R", "all", "advance"], "0")
        for row in data:
            if row.cell[0] == "load" and row.index == 1 and row.sign != 0:
                row.values["K"] = (row.values["R"][0] + 0.025 - 1e-11, 0.0)
        effects = parse(r.summarize(data, 2)["effects.tsv"])
        self.assertEqual(
            (effects[0]["severe"], effects[0]["affected_laws"]), ("16", "1")
        )
        with self.assertRaisesRegex(ValueError, "24 cells"):
            r.summarize(data[:-1], 2)

    def test_strata_and_costs(self):
        mean, se = r.paired([[0.0, 2.0], [1.0, 5.0]])
        self.assertEqual(mean, 2.0)
        self.assertEqual(se, math.sqrt(5) / 2)
        self.assertEqual(len(r.PRIMARY), 12)
        self.assertEqual(
            r.budget(1), [36120, 50400, 9744, 292320, 7720, 348, 4320, 120384]
        )
        with self.assertRaisesRegex(ValueError, "clock"):
            r.usage([0] * 316)

    def test_standalone(self):
        from collections import defaultdict

        table = parse(details.standalone(defaultdict(int), c.choose))
        self.assertEqual(len(table), 336)
        for row in table:
            self.assertEqual(
                int(row["anchor_labels"]) + int(row["probe_labels"]),
                int(row["updates"]) * 30,
            )
            if row["method"] == "Y":
                self.assertEqual(
                    (row["repeated_reads"], row["target_probe"]), ("2520", "0")
                )
            if row["method"] == "local":
                self.assertEqual((row["plan_backups"], row["deploy_B"]), ("108", "912"))
            if row["method"] == "R":
                self.assertEqual(
                    row["target_probe"], "36" if row["schedule"] == "early" else "24"
                )

    def test_missing(self):
        with (
            tempfile.TemporaryDirectory() as work,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            review_intake.inventory(Path(work))


if __name__ == "__main__":
    unittest.main()
