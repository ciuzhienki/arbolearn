"""Small offline tests for the inventory reconstruction and timing guards."""

import copy
import itertools
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import model
import panel
import review


def fake(seed=1_100_544, number=5):
    """Synthetic clocks with real feature sets, menus, and projected work."""
    selected = model.SPANS
    rows = []
    for task in panel.order(model.CASES, number):
        checksum, ledger = model.sample(seed, task, selected)
        shift = model.CASES.index(task) + number % 4 + number // 4
        times = []
        for arm in panel.order(model.ARMS, shift) + ["resume"]:
            work = copy.deepcopy(ledger[arm])
            work.update(
                blocks_ns=[1000] * 12,
                probe_ns=200,
                lookup_ns=300,
                restore_ns=100 * int(arm == "resume"),
            )
            times.append(
                {
                    "arm": arm,
                    "packed": 100,
                    "ready": 200,
                    "trained": 12300,
                    "exported": 12400,
                    "elapsed": 12500,
                    "work": work,
                }
            )
        rows.append(
            {
                "seed": seed,
                "trial": number,
                "workload": task,
                "common": 10,
                "check": 10,
                "replay": checksum,
                "timings": times,
                "losses": "a" * 64,
                "state": "c" * 64,
                "greedy": [0] * 13,
                "greedy_target": [0] * 13,
                "process": {
                    "pid": 1,
                    "warmup": panel.WARMUP,
                    "generation": 500,
                    "tick_ns": 1,
                    "median_tick_ns": 2,
                },
            }
        )
    return rows


class Inventory(unittest.TestCase):
    def test_arrivals_and_widths(self):
        rows = list(model.batches(51132, "mix"))
        self.assertEqual(len(rows), model.STEPS)
        self.assertEqual(rows[:2], list(model.batches(51132, "change"))[:2])
        self.assertNotEqual(rows, list(model.batches(51132, "change")))
        self.assertEqual(
            sorted(model.dimensions(51132, "mix")), sorted(model.SIZES * 3)
        )
        for batch in rows:
            self.assertEqual(len({(s, a) for s, a, _, _ in batch}), len(batch))
            self.assertTrue(
                all(0 <= s + a <= 12 and 0 <= z <= s + a for s, a, z, _ in batch)
            )

    def test_schedule_keys_and_demand(self):
        checksum, work = model.sample(1100544, "mix", model.SPANS)
        self.assertEqual(
            checksum, "e35b674776c021d8ac3220e251948711f979780deec1fc1fb9efd15968152c0b"
        )
        self.assertEqual(work["pair"]["checks"], 216)
        self.assertEqual(work["scan"]["checks"], 216 * 16)
        self.assertEqual(work["resume"]["restored"], 3)
        self.assertEqual(work["cursor"]["indexed"], 0)
        self.assertEqual(work["cursor"], work["repeat"])

    def test_tail_payload(self):
        rows = [(4, {1, 2}, 20)] * 384
        short = model.ledger(rows, "short", ())
        floats = 2 * 150 + model.PARAMS
        self.assertEqual(short["payload"], 4 * floats + 8 * (8 * 8 + 9))
        self.assertEqual(short["tables"], 48)
        self.assertEqual(short["refreshes"], 48 + 7)
        self.assertEqual(short["hidden"], (384 + 55) * 2)

    def test_probe_policy(self):
        rows = [(4, set(range(4)), 20)] * 32
        rows[1] = (4, {1, 2, 3, 4}, 20)
        self.assertEqual(model.choose(rows, 0, "pair", ()), (8, 16))
        self.assertEqual(model.choose(rows, 0, "union", ()), (0, 16))
        rows[1] = (4, set(range(4)), 20)
        rows[8] = (4, set(range(5)), 20)
        self.assertEqual(model.choose(rows, 0, "pair", ()), (32, 16))
        self.assertEqual(model.choose(rows, 0, "scan", ()), (0, 256))
        self.assertEqual(model.choose(rows, 0, "one", ()), (8, 8))
        self.assertEqual(
            model.choose([(16, set(range(13)), 80)], 0, "scan", ()), (32, 0)
        )

    def test_invalid_rows(self):
        rows = fake()
        self.assertEqual(panel.check_rows(rows, 1100544, 5, model.SPANS), 1)
        for key, value in (("replay", "0" * 64), ("greedy", [1] * 13), ("trial", True)):
            changed = copy.deepcopy(rows)
            changed[0][key] = value
            with self.assertRaises(ValueError):
                panel.check_rows(changed, 1100544, 5, model.SPANS)
        for key, value in (
            ("indexed", 200),
            ("restored", False),
            ("blocks_ns", [2] * 11),
            ("probe_ns", 900000),
            ("probe_ns", 0),
        ):
            changed = copy.deepcopy(rows)
            changed[0]["timings"][-1]["work"][key] = value
            with self.assertRaises(ValueError):
                panel.check_rows(changed, 1100544, 5, model.SPANS)

    def test_cross_host(self):
        panels = {k: fake() for k in panel.PANELS}
        other = copy.deepcopy(panels)
        review.compare(panels, other)
        other["b"][0]["state"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "cross-CPU"):
            review.compare(panels, other)


class Timing(unittest.TestCase):
    def test_complete_panel_balance(self):
        for slot, task in enumerate(model.CASES):
            orders = []
            positions = []
            for trial in range(40):
                positions.append(panel.order(model.CASES, trial).index(task))
                orders.append(panel.order(model.ARMS, slot + trial % 4 + trial // 4))
            self.assertEqual(
                len(set(zip(positions, map(tuple, orders), strict=True))), 40
            )
            for a, b in itertools.combinations(model.ARMS, 2):
                self.assertEqual(sum(row.index(a) < row.index(b) for row in orders), 20)

    def test_rank_and_harm(self):
        self.assertLess(review.bound(25), Fraction(1, 20))
        self.assertGreater(review.bound(26), Fraction(1, 20))

        def observations(i):
            first = {
                "arm": "full",
                "elapsed": 79 if i == 0 else 80 if i == 1 else i + 100,
            }
            second = {"arm": "pair", "elapsed": 100}
            return {"timings": [first, second] if i % 2 else [second, first]}

        out = review.estimate([observations(i) for i in range(80)], "full", "pair")
        self.assertEqual(
            (out["low"], out["high"]), (Fraction(124, 100), Fraction(155, 100))
        )
        self.assertEqual(out["severe"], 1)
        self.assertEqual(review.result(out, True), "faster")
        self.assertEqual(review.result(out, False), "descriptive")

    def test_host_rules(self):
        arm = {"arch": "aarch64", "governor": "unknown"}
        x86 = {"arch": "x86_64", "governor": "unknown"}
        row = {"load": [1.75, 0, 0], "pressure_10s": 10.0}
        self.assertTrue(panel.check_load(row, arm))
        self.assertFalse(panel.check_load(row, x86, ["performance"]))
        for change in (
            {"load": [1.8, 0.0, 0.0]},
            {"pressure_10s": None},
            {"pressure_10s": 10.001},
        ):
            self.assertFalse(panel.check_load(row | change, x86))
            with self.assertRaises(ValueError):
                panel.check_load(row | change, arm)

    def test_primary_needs_both_hosts(self):
        a = {"workload": "mix", "reference": "static", "decision": "faster"}
        for decision, expected in (
            ("faster", "supported"),
            ("slower", "failed"),
            ("descriptive", "unresolved"),
        ):
            self.assertEqual(review.primary([a, a | {"decision": decision}]), expected)

    def test_static_uses_validation_only_for_finalists(self):
        def schedule(seed, spans):
            sizes = model.dimensions(seed, "mix")
            times = [
                {
                    "arm": arm,
                    "work": {"blocks_ns": [cost[model.SIZES.index(n)] for n in sizes]},
                }
                for arm, cost in zip(model.CONTROLS, spans, strict=True)
            ]
            return [{"seed": seed, "timings": times}]

        development = schedule(
            1, [[1, 4, 1, 3], [2, 1, 4, 4], [3, 2, 2, 1], [4, 3, 3, 2]]
        )
        validation = schedule(
            2, [[2, 1, 2, 1], [3, 2, 1, 2], [1, 3, 2, 3], [2, 4, 1, 1]]
        )
        self.assertEqual(
            panel.choose({"develop": development, "validation": validation}),
            [0, 8, 0, 32],
        )

    def test_missing_or_extra_archive(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review.run(folder)
            for arch in panel.ARCHES:
                for name in panel.names(arch, panel.PANELS):
                    (folder / name).touch()
            review.check_folder(folder)
            (folder / "extra").touch()
            with self.assertRaises(ValueError):
                review.check_folder(folder)
            (folder / "extra").unlink()
            (folder / "x86_64-b.jsonl.xz").unlink()
            with self.assertRaises(ValueError):
                review.check_folder(folder)


if __name__ == "__main__":
    unittest.main()
