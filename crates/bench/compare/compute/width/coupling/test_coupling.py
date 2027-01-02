"""Small deterministic checks without a measurement archive or compiled library."""

import csv
import unittest
from itertools import product
from statistics import pvariance

from audit import Row, board, encode, fingerprint, root, simulate
from collect import sha, verify_inputs
from estimates import bands, comparison
from plan import BUDGETS, HERE, PANELS, RULES, TASKS, TRIALS, Job, inputs
from review import projection
from scoring import Label, boxes, maintenance


def table(name):
    return list(
        csv.DictReader(
            (HERE / (name + ".tsv")).read_text().splitlines(), delimiter="\t"
        )
    )


def job(index=0):
    return Job("Maintenance", index, index, (4, 6, 21, 2, 1), 128, 871, 89, 838)


class Protocol(unittest.TestCase):
    def test_local_lock(self):
        verify_inputs()
        self.assertEqual(
            sha((HERE / "source.sha256").read_bytes()),
            "49883f57dcde43350b059c16a3dea21a207902838daa1565d8c332505321547e",
        )
        data = inputs()
        for task in TASKS:
            chosen = [j for p in PANELS for j in data[p] if j.task == task]
            self.assertEqual(len(chosen), len(BUDGETS) * 2 * TRIALS)
            self.assertEqual(len({j.state for j in chosen}), 2 * TRIALS)
            for p in PANELS:
                roots = [
                    {j.state for j in data[p] if j.task == task and j.budget == b}
                    for b in BUDGETS
                ]
                self.assertEqual(roots[0], roots[1])

    def test_less_variance_more_errors(self):
        results = []
        for share in (False, True):
            values = []
            for event, u, v in product(range(4), (-5, 5), (-5, 5)):
                a = 10 if event == 0 else u
                b = 1 + (u if share and event != 0 else v)
                values.append(a - b)
            results.append((pvariance(values), sum(d > 0 for d in values)))
        self.assertEqual(results, [(62.5, 7), (25, 4)])

    def test_equal_occurrences_only(self):
        j = job()
        code = root(j)
        batch = [(0, code), (1, code), (0, code), (1, code)]
        first = [(31, code)]
        replies, observed = simulate(j, "Join", [first, batch, batch])
        reference, logical = simulate(j, "Map", [first, batch, batch])
        self.assertEqual(replies, reference)
        self.assertEqual(observed.work, [100, 95])
        self.assertEqual(observed.logical, logical.work)
        self.assertEqual(logical.work, [180, 171])
        self.assertEqual((observed.hits, observed.peak, observed.eligible), (4, 78, 2))
        singleton = {simulate(j, rule, [first, [(1, code)]])[0][-1] for rule in RULES}
        self.assertEqual(len(singleton), 1)

    def test_turn_and_reward(self):
        for mover in (0, 1):
            state = (2**24 - 2, 3, 5, mover)
            self.assertEqual(board(encode(state)), state)
            self.assertEqual(boxes(state), Label({0: 4 + 2 * mover}, 9))
        self.assertEqual(maintenance(job().state, 1), Label({0: 16, 1: 16, 2: 7}, 28))
        v = maintenance((0, 9, 24, 2, 2), 2)
        self.assertEqual(v.actions[0], 8 * 53)
        self.assertEqual(v.scale, 8 * 56)

    def test_cluster_pairing(self):
        rows = [
            (p, i, sign * (i + 1), 1)
            for p in PANELS
            for i in range(TRIALS)
            for sign in (-1, 1)
        ]
        self.assertEqual(bands(rows), (0.0,) * 5)
        with self.assertRaises(ValueError):
            bands(rows[1:])

    def test_strict_severity(self):
        base = Row(0, 1, 1, 0, 0, 0, 1, 0, 1, 0, (10,) * 5, 1)
        result = {("live", "Join"): base, ("live", "Plain"): base._replace(pick=1)}
        sample = [
            (p, job(i), result, Label({0: 0, 1: 1 + int(i == 0)}, 20))
            for p in PANELS
            for i in range(TRIALS)
        ]
        summary = comparison(sample, {}, "Plain")
        self.assertEqual(summary["harm"], 2)
        self.assertEqual(summary["losses"], 64)
        self.assertEqual(summary["time_ratio"], 1)

    def test_digest_and_clock(self):
        prefix = "L Plain 1 1 4 3 0 0 "
        suffix = " | 1:1 | 0:1 | 31:320:42:0"
        first = prefix + "1 2 3 4 5 6" + suffix
        second = prefix + "7 6 5 4 3 2" + suffix
        self.assertEqual(fingerprint([first]), fingerprint([second]))
        self.assertNotEqual(
            fingerprint([first]), fingerprint([first.replace("42", "43")])
        )
        self.assertEqual(projection("n\ttime_a\n1\t3"), projection("n\ttime_a\n1\t5"))
        self.assertNotEqual(
            projection("n\ttime_a\n1\t3"), projection("n\ttime_a\n2\t3")
        )
        with self.assertRaises(ValueError):
            projection("n\ttime_a\n1")

    def test_accounting(self):
        totals = [r for r in table("costs") if r["panel"] in PANELS]
        self.assertEqual(len(totals), 2)
        for name, prefix in (("live", "audit"), ("fixed", "fixed")):
            rows = [r for r in table(name) if r["budget"] == "both"]
            self.assertEqual(len(rows), 10)
            for r in rows:
                self.assertEqual(
                    int(r["logical"]),
                    sum(int(r[k]) for k in ("decisions", "shocks", "skipped")),
                )
            for field in ("requests", "logical"):
                self.assertEqual(
                    sum(int(r[field]) for r in rows),
                    sum(int(r[prefix + "_" + field]) for r in totals),
                )
            self.assertEqual(
                sum(int(r[prefix + "_ns"]) for r in rows),
                sum(int(r[prefix + "_ns"]) for r in totals),
            )
        for item in totals:
            for field in ("visits", "logical", "physical", "requests"):
                self.assertEqual(
                    int(item["five_" + field]), 5 * int(item["audit_" + field])
                )
        for gate in table("gates"):
            self.assertEqual((gate["savings_route"], gate["quality_route"]), ("0", "0"))


if __name__ == "__main__":
    unittest.main()
