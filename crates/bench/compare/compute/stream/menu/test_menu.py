# usage: python3 -BS test_menu.py
"""Offline checks for paired observation sets, transfer calibration, and wiring."""

import hashlib
import json
import struct
import unittest
from itertools import islice

import capture
import design as d
import recipes
import trajectory as t
import work
from records import canonical


class Menus(unittest.TestCase):
    def test_current_sweep_is_complete_and_future_actions_stay_hidden(self):
        legal = [[2, 0, 1], [1, 0], []]
        history = t.History(legal)
        g = t.e.tape.encoded(0.95)
        goal = (2, 0, 0)
        live = (1, 0, g)
        batch = [(0, 2, live), (1, 1, goal)]
        history.add(batch)
        self.assertEqual(history.seen, [4, 2, 0])
        self.assertEqual((history.backups, history.all, history.prefix), (1, 2, 1))
        wire = (
            bytes([0, 2, 1, 3])
            + struct.pack("<II", 0, g)
            + bytes([2, 1, 1, 2, 0])
            + bytes(9)
        )
        self.assertEqual(history.check.hexdigest(), hashlib.sha256(wire).hexdigest())
        history.add([(0, 2, live), (1, 0, goal)])
        self.assertEqual(history.seen, [4, 3, 0])
        self.assertEqual((history.backups, history.all, history.prefix), (2, 4, 3))

    def test_physical_order_and_first_maximum(self):
        order = [[2, 0, 1]]
        predictions = [[4.0, 4.0, 4.0]]
        counts = [[2, 1, 0]]
        self.assertEqual(t.e.actions(predictions, order, counts, 0), bytes([2]))
        self.assertEqual(t.e.actions(predictions, order, counts, 1), bytes([0]))
        with self.assertRaisesRegex(ValueError, "empty decision"):
            t.e.actions(predictions, order, counts, 3)

    def test_late_tickets_and_observations(self):
        for late in (True, False):
            self.assertEqual(sum(t.tickets(late, i) for i in range(1, 1537)), 1536)
        self.assertEqual(
            [t.tickets(True, i) for i in (384, 385, 768, 769, 1152, 1153)],
            [0, 2, 2, 0, 0, 2],
        )
        seed = 237
        model, _, _ = t.e.audit.oracle("lake")
        legal = []
        words = t.e.words(seed)
        for row in model:
            order = list(range(len(row)))
            t.e.tape.shuffle(order, words)
            legal.append(order)
            for _ in model[1:]:
                next(words)
        batches = t.sampled("lake", seed, legal, True)
        first = next(batches)
        expected = [(s, a) for s, a, _ in first]
        for batch in islice(batches, 383):
            self.assertEqual([(s, a) for s, a, _ in batch], expected)
        self.assertTrue(
            any(
                [(s, a) for s, a, _ in batch] != expected
                for batch in islice(batches, 384)
            )
        )

    def test_no_implicit_sharing_of_recipes(self):
        labels = dict.fromkeys(recipes.inventory(), 0)
        self.assertEqual(len(labels), 174)
        labels["all:ema2/1"] = 1.0
        labels["prefix:swa2/1"] = 1.0
        labels["all:read9/0"] = 2.0
        labels["plan/4"] = 3.0
        pools = recipes.groups(labels)
        self.assertEqual(pools["planner"][0], "plan/4")
        self.assertEqual(pools["all_fixed"][0], "all:ema2/1")
        self.assertEqual(pools["prefix_fixed"][0], "prefix:swa2/1")
        self.assertIn("all:read9/0", pools["all_grid"])
        self.assertNotIn("all:read9/0", pools["prefix_grid"])

    def test_aggregated_clocks_keep_common_setup(self):
        values = dict.fromkeys(work.MODELS, 20) | {
            "proof_both_ns": 5,
            "sampling_both_ns": 10,
            "average_bytes": 999999,
        }
        work.check("lake", [values, values])
        carried = values | {"reads_union_ns": 32}
        work.check("lake", [values, carried])
        with self.assertRaisesRegex(ValueError, "trajectory clocks"):
            work.check("lake", [values, carried | {"solo_reads_ns": 11}])
        with self.assertRaisesRegex(ValueError, "trajectory clocks"):
            work.check("lake", [values, values | {"setup_both_ns": 25}])
        with self.assertRaisesRegex(ValueError, "trajectory clocks"):
            work.check("lake", [values, values | {"train_ns": 19}])

    def test_reject_misaligned_or_truncated_bytes(self):
        pair = (400, 500)
        pieces = []
        for task, n in d.c.TASKS.items():
            r, m = d.c.shifted(task, *pair)
            info = {
                "spec": {
                    "task": task,
                    "seed": r,
                    "steps": 1536,
                    "batch": n,
                    "hidden": 127,
                    "sync": 28,
                    "gamma": 0.95,
                    "rate": 0.004,
                    "engine": "schedule",
                    "method": "double",
                    "boundary": "fit",
                    "inference": "resident",
                },
                "legal": [],
                "parameters": 0,
                "initial": m,
            }
            arm = {
                "reads": [[n] for n in d.READS],
                "windows": [{"end": n} for n in d.c.BUDGETS],
            }
            row = {
                "info": info,
                "arms": [arm, arm],
                "timing": [],
                "all_first": True,
                "late": False,
                "plans": [[], []],
            }
            pieces.append(b"\nmenu," + canonical(row) + bytes(n * 1536 * 13) + b"\n")
        stream = b"".join(pieces)
        out, _ = capture.parse(stream, pair, False)
        self.assertEqual(len(json.loads(out)), 2)
        with self.assertRaises(ValueError):
            capture.parse(stream[:-2], pair, False)
        with self.assertRaises(ValueError):
            capture.parse(stream, pair, True)
        with self.assertRaises(ValueError):
            capture.parse(stream, (400, 501), False)


if __name__ == "__main__":
    unittest.main()
