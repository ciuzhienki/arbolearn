"""Regression checks for using leftover steps on a smaller menu."""

import unittest

from bench.compare.options.selection.handoff.reuse import tail

ARCHIVE = tail.HISTORY.with_name("option-tail")


def case(rows, task, block, cap):
    return next(
        r
        for r in rows
        if (r["task"], r["block"], r["cap"]) == (task, str(block), str(cap))
    )


class TailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smoke = tail.read(ARCHIVE / "smoke.csv")
        cls.lake = case(cls.smoke, "slippery-large", 1800, 1536)

    def test_single_record_without_two_skills(self):
        first, *rest = self.smoke
        for replacement, message in [
            ([first, first], "absent pair"),
            ([first | {"cap": "1536"}], "absent pair"),
            ([], "schedule"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                tail.audit(replacement + rest, tail.PARTS["smoke"], {})

    def test_costs_and_parent_choices(self):
        for k, value, message in [
            ("h_spent", "1216", "h budget"),
            ("h_calls", "40", "call count"),
            ("tail_spent", "69", "tail budget"),
            ("tail_n", "0", "round count"),
            ("c_n", "43", "C prefix"),
            ("c_pick", "o", "full parent"),
            ("weakest", "0.01", "unchallenged"),
            ("o_gain", "nan", "nonfinite"),
            ("extend_pick", "k", "extend decision"),
        ]:
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, message):
                tail.choices(self.lake | {k: value})

    def test_no_extra_round_and_a_veto(self):
        row = case(self.smoke, "moderate-open", 1800, 6144)
        with self.assertRaisesRegex(ValueError, "unchanged wide"):
            tail.choices(row | {"h_pick": "ok"})
        veto = case(self.smoke, "moderate-open", 1800, 1536)
        self.assertEqual((veto["anchor_pick"], veto["stable_pick"]), ("ok", "k"))
        with self.assertRaisesRegex(ValueError, "stable decision"):
            tail.choices(veto | {"stable_pick": "ok"})
        with self.assertRaisesRegex(ValueError, "weakest margin"):
            tail.choices(veto | {"weakest": "-0.75"})

    def test_replay_preserves_evidence_and_changes_the_pick(self):
        name = "slippery-large"
        args = (name, 1727, 1536)
        old = case(tail.prior.read(tail.HISTORY / f"{name}.csv"), *args)
        row = case(tail.read(ARCHIVE / f"{name}.csv"), *args)
        tail.choices(row, old)
        self.assertEqual((row["h_pick"], row["extend_pick"]), ("u", "k"))
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            tail.choices(row, old | {"c_n": "43"})
        with self.assertRaisesRegex(ValueError, "paired correction"):
            tail.choices(row, old | {"h_ok": "0.001"})

    def test_a_win_can_turn_into_a_loss(self):
        task = "slippery-large"
        r = tail.score(case(tail.read(ARCHIVE / f"{task}.csv"), task, 1891, 6144))
        item = tail.compare({"task": task}, [r], "h", "stable")
        self.assertEqual((item["lost_wins"], item["new_losses"]), (1, 1))
        self.assertGreater(r["j_h"], r["j_c"])
        self.assertLess(r["j_stable"], r["j_c"])

    def test_archive_and_conditional_counts(self):
        tables = tail.results(tail.archive(ARCHIVE))
        for name, rows in tables.items():
            tail.table(ARCHIVE / f"{name}.csv", rows, False)
        for total in tables["summary"]:

            def matches(row, total=total):
                return row["part"] == total["part"] and row["cap"] == total["cap"]

            groups = [r for r in tables["conditions"] if matches(r)]
            self.assertEqual(sum(g["fits"] for g in groups), total["fits"])
            for item in tables["contrasts"]:
                if not matches(item) or item["task"] != "all":
                    continue
                self.assertEqual(item["delta"], "")
                if (item["ref"], item["arm"]) in tail.STEPS:
                    for k in ("changed", "wins", "ties", "losses"):
                        self.assertEqual(
                            sum(g[item["arm"] + "_" + k] for g in groups), item[k]
                        )


if __name__ == "__main__":
    unittest.main()
