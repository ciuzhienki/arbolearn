"""All interruption budgets on small public instances without experimental data."""

import unittest
from itertools import product

from start import (
    RULES,
    Plan,
    Witness,
    axis_checkpoints,
    fill,
    prepare,
    replay,
    solution,
)


def toy(jobs, budget):
    return Plan((budget, budget), tuple(((0, (0, 0)), (r, (w, w))) for r, w in jobs))


def enumeration(plan):
    answers = {}
    for path in product(*(range(len(s)) for s in plan.stages)):
        items = [row[a] for row, a in zip(plan.stages, path, strict=True)]
        if all(
            sum(c[j] for _, c in items) <= cap for j, cap in enumerate(plan.capacity)
        ):
            answers[path] = sum(r for r, _ in items)
    return answers


def at(rows, budget):
    return rows[min(budget, len(rows) - 1)]


class StartingPlans(unittest.TestCase):
    def test_each_pop_and_full_ties(self):
        idle = (0, (0, 0))
        stages = (
            (idle, (2, (1, 1)), (4, (4, 2))),
            (idle, (3, (2, 1)), (3, (1, 2))),
            (idle, (6, (1, 3)), (4, (2, 2))),
            (idle, (3, (1, 2)), (3, (2, 1))),
            (idle, (1, (1, 1)), (2, (1, 2))),
        )
        for cap in product(range(6), repeat=2):
            plan = Plan(cap, stages)
            legal = enumeration(plan)
            best = min((Witness(x, p) for p, x in legal.items()), key=Witness.rank)
            self.assertEqual(best, solution(plan))
            data = {r: replay(plan, r)[1] for r in RULES}
            base = data["Axis"]
            for k, other in zip(
                (32, 256, len(base)), axis_checkpoints(plan), strict=True
            ):
                row = at(base, k)
                path = sum(x * 3**i for i, x in enumerate(reversed(row.best.path)))
                self.assertEqual(
                    (row.best.gain, path, row.upper, row.pending),
                    (other.gain, other.path, other.upper, other.pending),
                )
                self.assertEqual(other.entered, min(len(base) - 1, k))
            for rule, rows in data.items():
                self.assertLessEqual(len(rows), len(base))
                self.assertLessEqual(
                    max(r.pending for r in rows), max(r.pending for r in base)
                )
                self.assertEqual(rows[-1].best, best)
                self.assertEqual(rows[-1].upper, best.gain)
                if rule != "Joint":
                    self.assertGreaterEqual(len(rows), len(data["Floor"]))
                for i, ref in enumerate(base):
                    item = at(rows, i)
                    self.assertEqual(legal[item.best.path], item.best.gain)
                    self.assertLessEqual(item.best.rank(), ref.best.rank())
                    self.assertGreaterEqual(item.upper, best.gain)
                    self.assertLessEqual(item.upper, ref.upper)

    def test_strict_improvement_and_price_tie(self):
        plan = toy([(2, 2), (6, 2)], 2)
        self.assertEqual(prepare(plan, "Axis")[1], Witness(2, (1, 0)))
        self.assertEqual(prepare(plan, "Warm")[1], Witness(6, (0, 1)))
        self.assertEqual(prepare(plan, "Warm")[3][1], (256, 0))
        self.assertEqual(len(replay(plan, "Warm")[1]), len(replay(plan, "Axis")[1]))

    def test_work_limit_reverses_the_order(self):
        plan = toy([(4, 4), (6, 2), (9, 4)], 4)
        self.assertEqual(prepare(plan, "Warm")[3], [(0, 0), (576, 0), (0, 576)])
        _, base = replay(plan, "Axis")
        paid, extra = replay(plan, "Warm")
        self.assertEqual((len(base) - 1, len(extra) - 1, paid), (10, 8, 6))
        self.assertEqual((base[0].best.gain, extra[0].best.gain), (4, 6))
        self.assertEqual((at(base, 9).best.gain, at(extra, 9).best.gain), (9, 9))
        self.assertEqual(at(extra, 9 - paid).best.gain, 6)
        self.assertEqual((base[4].pending, extra[4].pending), (1, 2))
        self.assertEqual(prepare(plan, "Pass")[1].gain, 9)
        self.assertEqual(prepare(plan, "Pass")[2], 6)

    def test_no_duplicate_failure(self):
        plan = toy([(3, 4)], 2)
        self.assertEqual(fill(plan, [(1, 0)], [(0, 1)]), (Witness(0, (0,)), 1))

    def test_repeated_jobs(self):
        plan = toy([(20, 28), (36, 33), (8, 7), *[(1, 4)] * 15], 39)
        for rule in RULES:
            _, rows = replay(plan, rule)
            strong = rule in ("Warm", "Floor")
            self.assertEqual(rows[0].best.gain, 37 if strong else 29)
            self.assertEqual(rows[128].best.gain, 37 if strong else 29)
            self.assertEqual(len(rows) - 1, 141 if strong else 293)

    def test_zero_gap_can_hide_an_earlier_tied_path(self):
        plan = toy([(3, 1), (3, 1)], 1)
        _, rows = replay(plan, "Warm")
        self.assertEqual(rows[0].best.gain, rows[0].upper)
        self.assertEqual(rows[0].best.path, (1, 0))
        self.assertEqual(rows[-1].best.path, (0, 1))

    def test_scope(self):
        with self.assertRaises(ValueError):
            replay(Plan((1, 1), (((0, (0, 0)), (1, (0, 1))),)), "Warm")
        with self.assertRaises(ValueError):
            replay(toy([(1, 1)], 1), "unknown")


if __name__ == "__main__":
    unittest.main()
