"""Selection and stopping conditions on synthetic complete panels."""

import unittest
from fractions import Fraction

if __package__:
    from . import plan, results
else:
    import plan
    import results

FIXED = {str(b): {"tree": "P4", "flat": "F4", "posterior": "K1"} for b in plan.BUDGETS}


def table(stage="dev-b", settings=None):
    names = plan.cells(stage, FIXED)
    timings = {"D": 500, "Z": 3, "A": 5, "K1": 80}
    results_by_move = {"Z": 1, "A": 1, "F4": 2}
    labels = {i: {0: 1, 1: 0, 2: -1} for i in range(plan.SIZE[stage])}
    replies = {}
    commands = plan.schedule(stage, 7, FIXED)
    for req in commands:
        config = (settings or {}).get((req.name, req.budget), {})
        cost = config.get("ns", timings.get(req.name, 100))
        action = config.get("action", results_by_move.get(req.name, 0))
        indices = range(req.start, req.start + req.n)
        if req.name == "D":
            replies[req.key] = {"ns": cost, "labels": {i: {0: 1} for i in indices}}
            continue
        replies[req.key] = {
            "ns": cost,
            "model_ns": 1,
            "waves": 1,
            "calls": [req.n],
            "terminal": 0,
            "unique": req.n if req.audit else 0,
            "rows": {
                i: {
                    "action": action,
                    "counts": {0: 0, 1: 0, 2: 0},
                    "transitions": 0,
                    "depth": 0,
                    "policy": {j: int(action == j) for j in (0, 1, 2)},
                }
                for i in indices
            },
        }
    groups = results.group(stage, FIXED, labels, commands, replies)
    if len(groups) != len(names) * (1 if stage == "dev-a" else 2):
        raise ValueError("cell coverage")
    return groups


class Tests(unittest.TestCase):
    def test_ordered_schedule(self):
        for stage, count in plan.SIZE.items():
            q = plan.schedule(stage, 88, FIXED)
            self.assertEqual(len({r.key for r in q}), len(q))
            if stage == "dev-a":
                self.assertEqual(len(q), 160)
                continue
            self.assertEqual(max(r.start for r in q if r.n == 32), count - 32)
            self.assertEqual(max(r.start for r in q if r.n == 1), count // 8 - 1)
            for n in (1, 32):
                order = [
                    (r.name, r.budget)
                    for r in q
                    if r.n == n and r.start == 0 and r.tag == "first"
                ]
                reverse = [
                    (r.name, r.budget)
                    for r in q
                    if r.n == n and r.start == 0 and r.tag == "second"
                ]
                self.assertEqual(order, reverse[::-1])

    def test_stable_tuning(self):
        t = table("dev-a")
        self.assertEqual(
            results.tune(t)["32"], {"tree": "T16", "flat": "F8", "posterior": "K25"}
        )
        self.assertEqual(t["F4", 128, 32].row("dev-a", None)["severe"], 128)
        self.assertEqual(t["Z", 0, 32].row("dev-a", None)["best_seen"], 0)
        self.assertEqual(
            results.tune(table("dev-a", {("K25", 32): {"action": 1}}))["32"][
                "posterior"
            ],
            "K1",
        )

    def test_inclusive_points(self):
        self.assertTrue(
            results.valid("speed", Fraction(1, 50), Fraction(1, 50), Fraction(4, 5))
        )
        self.assertTrue(results.valid("speed", 0.02, 0.02, 0.8))
        self.assertFalse(results.valid("speed", 0, 0, 0.801))
        self.assertTrue(results.valid("quality", -0.04, 0.02, 1.2))
        self.assertFalse(results.valid("quality", -0.03, 0.0, 1.0))
        self.assertFalse(results.valid("quality", -0.1, 0.021, 1.0))

    def test_gate_and_displacement(self):
        base = table()
        choice, _, screen = results.assess("dev-b", 13, base, FIXED)
        self.assertEqual(
            choice, {"method": "K1", "budget": 32, "batch": 32, "objective": "speed"}
        )
        self.assertEqual(sum(row["advance"] for row in screen), 4)
        for cell, setting in (
            (("D", 0), {"ns": 96}),
            (("A", 0), {"action": 0}),
            (("M16", 32), {"ns": 80}),
        ):
            with self.subTest(cell=cell):
                t = table(settings={cell: setting})
                self.assertIsNone(results.assess("dev-b", 13, t, FIXED)[0])
        t = table("validation")
        self.assertEqual(results.assess("validation", 13, t, FIXED, choice)[0], choice)

    def test_select_quality_before_latency(self):
        settings = {(name, 128): {"action": 1} for name in ("T16", "P4")}
        settings["K1", 128] = {"ns": 98}
        choice = results.assess("dev-b", 13, table(settings=settings), FIXED)[0]
        self.assertEqual(
            choice, {"method": "K1", "budget": 128, "batch": 32, "objective": "quality"}
        )

    def test_latency_veto_and_slow_batch(self):
        t = table()
        s = t["T16", 32, 1]
        s.audit[0]["rows"][0]["action"] = 1
        self.assertEqual(results.discrepancy(t, ("T16", 32)), 1)
        self.assertEqual(results.time_ratio(t["K1", 32, 1], s), Fraction(4, 5))
        t["K1", 32, 32].first[2]["ns"] = 800
        self.assertEqual(
            results.time_ratio(t["K1", 32, 32], t["T16", 32, 32]), Fraction(17, 10)
        )
        _, _, rows = results.assess("dev-b", 13, t, FIXED)
        self.assertFalse(any(c["advance"] and c["budget"] == 32 for c in rows))


if __name__ == "__main__":
    unittest.main()
