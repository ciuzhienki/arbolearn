"""Check paired decisions, calibration, and simulator accounting."""

import copy
import unittest

import fits
import handoffs
import records
import steps


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_steps = records.read_step("pilot")
        cls.test_fits = records.read_fit("pilot")

    def setUp(self):
        self.row = copy.deepcopy(
            next(r for r in self.test_steps if r["task"] == "braking")
        )
        self.fit = copy.deepcopy(
            next(r for r in self.test_fits if r["task"] == "braking")
        )

    def reject(self):
        with self.assertRaises(AssertionError):
            records.check_step(self.row, "pilot", 0)

    def test_calls_cannot_be_undercounted_in_both_arms(self):
        _, arms = next(t for t in self.row["trials"] if t[0])
        for a in arms[:2]:
            a[3] -= 1
        self.reject()

    def test_matched_leaves(self):
        _, arms = next(t for t in self.row["trials"] if t[0])
        arms[1][4] -= 1
        self.reject()

    def test_validation_controls_the_choice(self):
        self.row["pick"] ^= 1
        self.reject()

    def test_shadow_keeps_direct_outcomes(self):
        self.row["trials"][0][1][3][0] += 0.001
        self.reject()

    def test_report_deployment_and_audit_separately(self):
        dispatch = next(r for r in self.test_steps if r["task"] == "dispatch")
        full = steps.metrics(dispatch, "full")
        self.assertEqual((full["policy_edges"], full["policy_infer"]), (1280, 1152))
        zero = steps.metrics(self.row, "direct")
        self.assertEqual(zero["env"], zero["policy_infer"])
        self.assertEqual(zero["policy_edges"], 0)
        self.assertGreater(zero["diagnostic_edges"], 0)

    def test_average_by_fit(self):
        u = fits.paired([0, 2])
        self.assertAlmostEqual(u["mean"], 1.0)
        self.assertAlmostEqual(u["se"], 1.0)
        self.assertEqual((u["gains"], u["ties"], u["losses"]), (1, 1, 0))

    def test_budget_includes_training_used_for_validation(self):
        self.fit["early"] = 0
        x = fits.charges(self.fit, "early")
        self.assertEqual((x["updates"], x["episodes"]), (512, 64))
        self.assertEqual(x["extra"], sum(self.fit["valid_steps"][:2]))
        y = fits.charges(self.fit, "average")
        self.assertEqual(
            (y["updates"], y["extra"], y["parameter_reads"]), (1024, 0, 1560)
        )

    def test_no_lost_trajectory_can_be_dropped(self):
        self.fit["diagnosis"]["cases"].pop()
        with self.assertRaises(AssertionError):
            records.check_fit(self.fit, "pilot", 0)

    def test_discount_starts_at_disagreement(self):
        first = [2, 0, 1, 0.1, 0.2, False, False]
        arm = [0, False, 3, 0, 0, 1, 0]
        alternative = arm.copy()
        alternative[2] = 4
        r = {
            "seed": 0,
            "test": 1,
            "valid": [],
            "pick": 0,
            "trials": [[first, [arm, alternative, alternative]]],
        }
        result = steps.causal(r, {0: []})
        self.assertAlmostEqual(result["discounted_gain"], 0.95)
        self.assertEqual((result["first"], result["later"]), (1, 0))

    def test_last_successful_handoff_can_follow_an_earlier_loss(self):
        direct = [500, True, 500, 0, 0, 1, 0]
        once = [120, False, 120, 0, 0, 1, 0]
        full = [55, False, 55, 110, 108, 4, 0]
        record = {"seed": 1, "test": 2, "trials": [[[1], [direct, once, full, direct]]]}
        chain = [[1, 500, 1], [3, 120, 0], [8, 500, 1], [12, 88, 0]]
        event = [2, 0, 1, 0.02, 0.03, 0.01, 0.01, 0.02]
        log = {
            "seed": 1,
            "test": 2,
            "trials": [[chain, event]],
            "replayed": 55,
            "edges": 220,
            "leaves": 216,
            "suffix": 1184,
            "angles": 4,
        }
        result = handoffs.audit(record, log)
        self.assertEqual(
            (result["critical"], result["time"], result["step_loss"]), (1, 8, 412)
        )
        self.assertEqual((result["better"], result["worse"]), (1, 3))
        self.assertEqual(result["prior_failure"], 1)
        event[0] = 0
        with self.assertRaises(AssertionError):
            handoffs.audit(record, log)

    def test_reconstruct_complete_cartpole_suffixes(self):
        results = handoffs.compare(records.read_step("c") + records.read_step("d"))
        self.assertEqual(sum(x["critical"] for x in results), 141)
        self.assertEqual(sum(x["changes"] for x in results), 9435)
        self.assertEqual(sum(x["work"]["suffix"] for x in results), 1128611)


if __name__ == "__main__":
    unittest.main()
