"""Exercise the crossover design and record checks with synthetic service replies."""

import itertools
import unittest

import check
import decisions
import order
import ratios
import study
import test_ratios
from test_transition import ROOT, ending

KEYS = ["00" * 32, "ab" * 32]


def fake(req):
    n = req.n
    trace, visits = ending(req.budget)
    return {
        "type": "R",
        "id": req.name,
        "mode": req.mode,
        "start": req.start,
        "n": n,
        "budget": req.budget,
        "audit": req.audit,
        "ns": 100,
        "root_ns": 10,
        "prepare_ns": 5,
        "host_tail_waves": 0,
        "host_tail_ns": 0,
        "waves": req.budget + 1,
        "physical": n * (req.budget + 1),
        "tree_bytes": 8,
        "workspace_bytes": 10,
        "action": [0] * n,
        "visits": visits * n,
        "value": [0.0, -0.0] * n,
        "improved": ([1.0] + [0.0] * 64) * n,
        "policy_value": [1.0, -1.0] * n,
        "qvalues": [0.0] * 130 * n,
        "trace": [[x] * n for x in trace] if req.audit else None,
        "logical": 5 * n if req.audit else None,
        "terminal": 2 * n if req.audit else None,
        "padding": (req.budget - 4) * n if req.audit else None,
    }


class Service(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual(len(order.requests("audit", KEYS)), 1056)
        for offset in (0, 4):
            pairs = {}
            for i in range(4):
                group = order.requests(f"part{i + offset}", KEYS)
                self.assertEqual(len(group), 1072)
                self.assertEqual(len({r.name for r in group}), 1072)
                self.assertEqual(sum(r.phase == "warm" for r in group), 16)
                for j in range(0, len(group), 4):
                    group4 = group[j : j + 4]
                    first = group4[0]
                    key = (first.phase, *first.cell[1:])
                    self.assertTrue(all(r.cell[1:] == first.cell[1:] for r in group4))
                    pairs.setdefault(key, []).append([r.mode for r in group4])
            for rows in pairs.values():
                self.assertTrue(
                    all(set(col) == set(order.MODES) for col in zip(*rows, strict=True))
                )
                adj = [x for row in rows for x in itertools.pairwise(row)]
                self.assertCountEqual(adj, itertools.permutations(order.MODES, 2))

    def test_keys(self):
        self.assertNotEqual(*order.committed(KEYS))
        for keys in [KEYS[:1], KEYS[:1] * 2, ["00", "01"], [KEYS[0], KEYS[1].upper()]]:
            with self.assertRaises(ValueError):
                order.committed(keys)

    def test_audit_and_timing(self):
        boards = [ROOT] * 256
        labels = [{0: 1, 8: -1}] * 256
        expected = {}
        for n in order.SHAPES:
            req = order.Request("queue", 32, 128, n, "audit")
            row = fake(req)
            check.verify(row, req, boards, labels, expected)
            for key, value in [
                ("terminal", 0),
                ("padding", 0),
                ("waves", 32),
                ("visits", [0] * 65 * n),
                ("action", [1] * n),
                ("value", [float("inf"), 0.0] * n),
            ]:
                with self.assertRaises(ValueError):
                    check.verify(row | {key: value}, req, boards, labels, {})
            timed = order.Request("queue", 32, 128, n, "time")
            reply = fake(timed)
            check.verify(reply, timed, boards, labels, expected)
            for key, value in [
                ("action", [8] * n),
                ("value", [0.0, 0.0] * n),
                ("trace", row["trace"]),
                ("root_ns", 101),
            ]:
                with self.assertRaises(ValueError):
                    check.verify(reply | {key: value}, timed, boards, labels, expected)

    def test_metrics(self):
        labels = [{0: 1, 8: -1}] * 256
        audits = {req.cell: fake(req) for req in order.requests("audit", KEYS)}
        audits["queue", 32, 128, 1]["value"][1] = 0.0
        audits["host", 128, 128, 32]["action"][0] = 8
        tables, valid = decisions.tables(audits, labels)
        self.assertFalse(valid[1, 32, "queue", "capture"])
        self.assertTrue(valid[1, 32, "queue", "host"])
        self.assertFalse(valid[32, 128, "queue", "host"])
        self.assertEqual(sum(valid.values()), 10)
        self.assertEqual(sum(x["severe"] for x in tables["quality.tsv"]), 1)

    def test_storage_follows_the_input(self):
        replies = {req.cell: fake(req) for req in order.requests("audit", KEYS)}
        for row in replies.values():
            if row["mode"] != "host":
                row["workspace_bytes"] += row["start"]
        check.storage(replies)
        replies["queue", 32, 128, 1]["workspace_bytes"] += 1
        with self.assertRaises(ValueError):
            check.storage(replies)

        rows, plans, valid = test_ratios.fixture()
        for row in rows:
            if row["mode"] != "host":
                row["workspace_bytes"] += row["start"]
        output = ratios.tables(rows, plans, valid)["timing.tsv"]
        for item in output:
            if item["mode"] != "host":
                self.assertEqual(
                    item["workspace_bytes"] - item["workspace_min_bytes"],
                    128 - item["n"],
                )
        next(x for x in rows if x["mode"] == "eager")["workspace_bytes"] += 1
        with self.assertRaises(ValueError):
            ratios.tables(rows, plans, valid)

    def test_unique(self):
        with self.assertRaises(ValueError):
            check.unique([("n", 1), ("n", 32)])
        self.assertNotEqual(study.compact([-0.0]), study.compact([0.0]))


if __name__ == "__main__":
    unittest.main()
