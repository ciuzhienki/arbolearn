"""Exercise the transport join on synthetic audits and paired clocks."""

import unittest
from copy import deepcopy
from fractions import Fraction

if __package__:
    from . import cost, qualification, test_cost, test_quality
else:
    import cost
    import qualification
    import test_cost
    import test_quality


def pick(tables, key, n, cores, left, right, **kwargs):
    return test_quality.pick(
        tables[key], n=n, cores=cores, left=left, right=right, **kwargs
    )


class TestQualification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        jobs = test_cost.fixture()
        for job in jobs:
            for r in job["records"]:
                if (job["cores"], r["phase"], r["n"], r["budget"]) != (
                    1,
                    "time",
                    32,
                    32,
                ):
                    continue
                if r["start"] in (0, 32):
                    if r["mode"] == "capture":
                        r["ns"] = (
                            19000 if job["pair"] == 5 and r["start"] == 0 else 9000
                        )
                    if r["mode"] == "queue":
                        r["ns"] = (
                            20000 if job["pair"] == 5 and r["start"] == 32 else 10000
                        )
        expected, labels = test_quality.fixture()
        test_quality.change(expected[1, 32, "host", 4], 0, 2)
        test_quality.change(expected[32, 128, "queue", 0], 3, 3)
        test_quality.change(expected[32, 128, "replay", 0], 5, 3)
        cls.source = cost.tables(jobs) | test_quality.quality.tables(expected, labels)
        cls.joined = deepcopy(cls.source)
        qualification.join(cls.joined)

    def test_all_rows_preserved_and_four_cells_required(self):
        for k in ("screen", "contrasts"):
            rows = self.joined[k]
            self.assertEqual(
                len(test_quality.review.tsv(rows).splitlines()), len(rows) + 1
            )
            for old, new in zip(self.source[k], rows, strict=True):
                self.assertEqual(old, {name: new[name] for name in old})
                self.assertIn("conservative_return_5", new)
                if k == "screen":
                    for level in (5, 10):
                        self.assertEqual(
                            new[f"conservative_pass_{level}"], old[f"all_{level}"]
                        )
                        self.assertEqual(
                            new[f"conservative_pass_{level}_cells"],
                            old[f"pass_{level}_cells"],
                        )
        r = pick(self.joined, "screen", 1, 1, "capture", "replay")
        self.assertTrue(r["raw_discrete_10"])
        self.assertEqual(r["conservative_return_10_cells"], 2)
        self.assertFalse(r["conservative_return_10"])
        self.assertTrue(r["conservative_return_5"])

    def test_cancellation_and_ties(self):
        r = pick(self.joined, "screen", 32, 2, "queue", "replay")
        self.assertTrue(r["raw_pass_5"])
        self.assertEqual(
            (r["better"], r["worse"], r["severe"], r["worst_loss"]), (1, 1, 1, 2)
        )
        self.assertEqual(r["raw_return_5_cells"], 3)
        self.assertFalse(
            r["equal_return"] or r["raw_return_5"] or r["conservative_return_5"]
        )
        tied = pick(self.joined, "screen", 1, 1, "bridge", "host")
        self.assertTrue(tied["raw_return_5"])
        self.assertFalse(tied["raw_discrete_5"])

    def test_marginal_pass_with_paired_tail_penalty(self):
        args = (32, 1, "capture", "queue")
        r = pick(self.joined, "contrasts", *args, budget=32, empty=4, adjusted=False)
        self.assertEqual(r["p95_ratio"], Fraction(19, 20))
        self.assertEqual(r["paired_p95"], Fraction(19, 10))
        self.assertTrue(r["raw_tail_risk"] and r["raw_discrete_5"])
        self.assertIsNone(r["adjusted_tail_risk"])
        s = pick(self.joined, "screen", *args)
        self.assertEqual(s["raw_tail_risk_cells"], 1)
        self.assertIsNone(s["adjusted_tail_risk_cells"])

    def test_only_the_adjusted_comparison_warns(self):
        jobs = test_cost.fixture()
        for job in jobs:
            for r in job["records"]:
                if (job["cores"], r["mode"], r["n"], r["budget"], r["start"]) == (
                    1,
                    "replay",
                    32,
                    128,
                    96,
                ):
                    r["host_tail_waves"] = 40
                    r["host_tail_ns"] = 3840
        t = cost.tables(jobs) | {"agreement": self.source["agreement"]}
        qualification.join(t)
        s = pick(t, "screen", 32, 1, "capture", "replay")
        self.assertEqual(s["raw_tail_risk_cells"], 0)
        self.assertEqual(s["adjusted_tail_risk_cells"], 1)
        self.assertEqual(s["paired_tail_over_5_cells"], 1)
        self.assertTrue(s["raw_pass_5"] and not s["conservative_pass_5"])

    def test_inconsistent_return_flag_is_rejected(self):
        t = deepcopy(self.source)
        r = next(
            r
            for r in t["agreement"]
            if r["left"] == "queue" and r["right"] == "replay" and r["severe"]
        )
        r["equal_return"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            qualification.join(t)

    def test_missing_or_duplicate_inputs_fail_before_writing(self):
        for field in ("agreement", "screen", "contrasts"):
            for duplicate in (True, False):
                t = deepcopy(self.source)
                if duplicate:
                    t[field].append(t[field][0])
                else:
                    t[field].pop(0)
                with self.assertRaises(ValueError):
                    qualification.join(t)
                self.assertNotIn("raw_pass_5", t["contrasts"][0])


if __name__ == "__main__":
    unittest.main()
