"""Check the schedule, mode identity, budgets, and recovery using public fixtures."""

import itertools
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import attempt
import cost
import experiment
import recheck
import routes
import test_cost
import test_quality
from routes import order, s


class Collection(unittest.TestCase):
    def test_cost_and_order(self):
        key = "0" * 64
        cells = defaultdict(list)
        masks = []
        for pair in range(6):
            left, right = routes.JOBS[1 + 2 * pair : 3 + 2 * pair]
            lefts = routes.requests(left, key)
            self.assertEqual(
                order.commands(lefts), order.commands(routes.requests(right, key))
            )
            self.assertEqual(len(lefts), 480)
            masks.append(tuple(len(routes.placement(x, (1, 2))) for x in (left, right)))
            for start in range(0, len(lefts), 6):
                group = lefts[start : start + 6]
                k = {(r.phase, r.budget, r.start, r.n) for r in group}
                self.assertEqual(len(k), 1)
                cells[k.pop()].append(tuple(r.mode for r in group))
            for factor, reqs, calls, rows in (
                (1, lefts, 38880, 219672),
                (2, routes.requests("audit", key), 69984, 311040),
            ):
                self.assertEqual(factor * sum(r.budget + 1 for r in reqs), calls)
                self.assertEqual(factor * sum(r.n * (r.budget + 1) for r in reqs), rows)
        self.assertEqual(masks.count((1, 2)), 3)
        self.assertEqual(masks.count((2, 1)), 3)
        self.assertEqual(len(cells), 80)
        for orders in cells.values():
            self.assertEqual(len(orders), 6)
            for col in zip(*orders, strict=True):
                self.assertCountEqual(col, cost.MODES)
            pairs = Counter(p for row in orders for p in itertools.pairwise(row))
            self.assertEqual(pairs, Counter(itertools.permutations(cost.MODES, 2)))

    def test_isolated_audit_keys(self):
        rows, labels = test_quality.fixture()
        req = order.Request("replay", 32, 0, 1, "time")
        x = rows[1, 32, "replay", 0]
        original = {
            **x,
            "tree_bytes": None,
            "workspace_bytes": None,
            "host_tail_waves": 0,
        }
        other = {**original, "mode": "bridge", "value": [0.5, 0.0]}
        expected = {req.cell: original, ("bridge", 32, 0, 1): other}
        r = {
            **original,
            **dict.fromkeys(routes.check.LOG),
            "type": "R",
            "id": req.name,
            "ns": 50,
            "root_ns": 1,
            "prepare_ns": 1,
            "host_tail_ns": 0,
            "audit": False,
        }
        result = routes.verify(r, req, [], labels, expected)
        self.assertEqual(result["mode"], "replay")
        for change in ({"value": other["value"]}, {"mode": "bridge"}, {"id": "wrong"}):
            with self.assertRaises(ValueError):
                routes.verify({**r, **change}, req, [], labels, expected)

    def test_recover_original_only(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(attempt, "HERE", Path(temp)),
        ):
            root = Path(temp)
            failed = root / "first"
            failed.mkdir()
            keys = ["a", "b"]
            s.save(root / "claim.json", {"source": "example"})
            s.save(failed / "session.json", {"source": "example", "keys": keys})
            try:
                raise ValueError("private marker")
            except ValueError as e:
                fault = attempt.fault("audit", e)
            self.assertNotIn("private marker", str(fault))
            s.save(failed / "failed.json", fault)
            data = attempt.recover(failed, root / "again", keys, "integrity")
            with self.assertRaises(ValueError):
                attempt.check(failed, keys, "slow")
            with self.assertRaises(ValueError):
                attempt.check(failed, keys[::-1], "worker")
            with self.assertRaises(ValueError):
                attempt.recover(failed, failed, keys, "worker")
            s.save(root / "recovery.json", {"recovery": data})
            claim = {"recovery": data}
            self.assertEqual(attempt.registration(root / "again", claim, keys), claim)
            s.save(root / "again/previous/extra", {})
            with self.assertRaises(ValueError):
                attempt.registration(root / "again", claim, keys)

    def test_outputs(self):
        expected, labels = test_quality.fixture()
        for row in expected.values():
            if row["mode"] not in cost.CPU:
                row.update(tree_bytes=40, workspace_bytes=100)
        tab = {**cost.tables(test_cost.fixture()), **experiment.audit(expected, labels)}
        tab["exact"] = [
            {
                "n": n,
                "empty": h,
                "phase": "warm",
                "requests": 96 if n == 1 else 12,
                "unique": 16 if n == 1 else 64,
                "median_ns": 19,
            }
            for n, h in itertools.product((1, 32), (4, 8))
        ]
        recheck.extras(tab)
        recheck.qualification.join(tab)
        for rows in tab.values():
            routes.base.tsv(rows)
        for row in tab["timing"]:
            self.assertGreater(row["decisions_s"], 0)
            self.assertEqual(row["cores"] == 1, row["median_vs_exact"] is not None)
        expected[1, 32, "replay", 0]["value"] = [0.25, 0.0]
        with self.assertRaises(ValueError):
            experiment.audit(expected, labels)


if __name__ == "__main__":
    unittest.main()
