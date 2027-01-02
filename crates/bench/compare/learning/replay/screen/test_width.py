"""Exercise exact ties, cost accounting, and the observed width counterexamples."""

import copy
import json
import unittest

import traces
import width
import width_cost


class Width(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {(r["task"], r["seed"]): (r, p) for r, _, p in width.tasks()}

    def simulate(self, task, seed, cap, rule):
        r, paths = self.samples[task, seed]
        return width.simulate(range(32), cap, rule, **width.make(r, paths, 1))

    def test_direct_can_tie_but_search_must_win(self):
        for target, reward, winner, needed, calls in (
            (1, 0, 0, 0, 0),
            (0.5, 0, 0, 16, 1),
            (0.5, 1, 1, 17, 2),
        ):
            q = width.simulate(
                range(32),
                32,
                "admit",
                l=0,
                h=1,
                target=target,
                unit=32,
                rewards=[reward] * 32,
                d=[1] * 32,
                n=[1] * 32,
                paths=[([0, 1], [0, 1], 1)] * 32,
                pick=winner,
            )
            self.assertEqual(
                (q["search"], q["scalls"], q["partial"]), (needed, calls, 0)
            )

    def test_no_unfinished_work_on_the_first_decisive_prefix(self):
        single = self.simulate("cartpole", 9452831, 1, "fixed")
        wide = self.simulate("cartpole", 9452831, 32, "fixed")
        self.assertEqual((wide["finished"], wide["partial"]), (11, 21 * 83))
        for cap in range(1, 33):
            bounded = self.simulate("cartpole", 9452831, cap, "admit")
            for key in (
                "finished",
                "partial",
                "model",
                "leaves",
                "search",
                "unstarted",
                "pick",
            ):
                self.assertEqual(bounded[key], single[key])
        self.assertEqual(
            (bounded["search"], bounded["scalls"], bounded["empty"]), (991, 232, 1)
        )

    def test_an_out_of_order_completion_can_save_an_extra_step(self):
        fixed = self.simulate("braking", 9451701, 31, "fixed")
        bounded = self.simulate("braking", 9451701, 31, "admit")
        self.assertEqual(
            (fixed["partial"], fixed["search"], bounded["search"]), (7, 157, 158)
        )

    def test_work_need_not_increase_with_width(self):
        narrow, wide = (
            self.simulate("cartpole", 9452718, cap, "fixed") for cap in (24, 25)
        )
        self.assertEqual((narrow["search"], wide["search"]), (4367, 3884))

    def test_reject_changed_cost_or_action(self):
        with (traces.ARCHIVE / "screen/width/measured.jsonl").open() as fp:
            item = json.loads(next(fp))
        r, p = self.samples[item["task"], item["seed"]]
        rows = width_cost.restore(item, r, p)
        self.assertEqual(width_cost.pack(rows), item)
        changed = copy.deepcopy(item)
        changed["runs"][0][1] += 1
        with self.assertRaises(AssertionError):
            width_cost.restore(changed, r, p)
        rows[1]["direct"]["episodes"][0][0] = ""
        with self.assertRaises(AssertionError):
            width_cost.restore(width_cost.pack(rows), r, p)


if __name__ == "__main__":
    unittest.main()
