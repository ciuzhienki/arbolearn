# usage: python3 -BS checks/test_diagnostics.py
"""Check decisions and costs with synthetic examples."""

import unittest
from collections import defaultdict

import diagnostics as check
from diagnostics import costs, intervals


class NumericalDecision(unittest.TestCase):
    def test_all_ties_do_not_support_a_positive_result(self):
        deltas = [1e-15, 1e-15, 2e-15, 2e-15] * 96
        self.assertEqual(intervals.counts(deltas)[:3], (0, 384, 0))
        self.assertEqual(intervals.inference(deltas, 1, (1e-15, 2e-15))[-2:], (1, 1))
        cleaned = check.trimmed(deltas)
        self.assertEqual(intervals.inference(cleaned, 1, (0.0, 0.0))[-2:], (0, 0))
        self.assertEqual(check.trimmed([1e-10, -1e-10, -1.01e-10]), [0, 0, -1.01e-10])

    def test_tolerant_selection_prefers_late_then_listed(self):
        means = {"576": 0.1, "640": 0.1 - 1e-13, "ema8": 0.2, "uniform": 0.2 - 1e-13}
        self.assertEqual(check.shortlist(means, means, 3), ["uniform", "ema8", "640"])

    def test_conjunction_rejects_one_failed_comparison(self):
        scores = defaultdict(list)
        scores["stable"] = [(1, 1)] * 17 + [(1, 0)]
        scores["confidence"] = [(1, 1)] * 18
        scores["uniform"] = [(1, 1)] * 12
        table = check.flags({"trial": scores})
        self.assertIn("trial\tstable\t18\t18\t17\t0\n", table)
        self.assertIn("trial\tconfidence\t18\t18\t18\t1\n", table)
        scores["stable"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete decision"):
            check.flags({"trial": scores})

    def test_neighboring_bootstrap_ranks_share_the_same_samples(self):
        v = tuple(range(8))
        groups = {v: v}
        inner, outer = check.resample({v}, 2500)
        self.assertEqual(inner, intervals.bootstrap(groups, 2500))
        self.assertEqual(outer, intervals.bootstrap(groups, 2500, alpha=0))

    def test_two_severe_pairs_fail_the_limit(self):
        self.assertLess(intervals.upper_loss(1, 192), 0.05)
        self.assertGreater(intervals.upper_loss(2, 192), 0.05)

    def test_replacing_the_only_bad_action_restores_the_reference(self):
        edges, states, truth = check.audit.oracle("cliff")
        best = bytes(truth[s].index(max(truth[s])) for s in states)
        left = next(i for i, edges in enumerate(edges[36]) if edges[0][1] == 36)
        failed = best[:36] + bytes([left])
        idx, score, count = check.failures.replace_one("cliff", failed, best)
        self.assertEqual((idx, count), (36, 1))
        self.assertEqual(score, check.audit.returns("cliff", best)[0])
        self.assertLess(check.audit.returns("cliff", failed)[0], score)


class CostOrigins(unittest.TestCase):
    def test_matched_budget_and_early_exit(self):
        fixed = costs.expense("lake", 1536, "512")
        self.assertEqual(fixed["solo_rows"], 512 * 44)
        self.assertEqual(fixed["matched_rows"], 1536 * 44)
        self.assertEqual(fixed["matched_probes"], 18)
        self.assertEqual(fixed["solo_payload"], 0)
        self.assertEqual(fixed["continued_payload"], fixed["inference_bytes"])
        with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
            costs.expense("lake", 768, "1536")

    def test_exchange_control_needs_two_fits(self):
        ref = costs.expense("cliff", 768, "exchange_stable")
        own = costs.expense("cliff", 768, "stable")
        self.assertEqual(ref["peer_rows"], 768 * 148)
        self.assertEqual(ref["matched_peer_probes"], 12)
        self.assertEqual((ref["solo_probes"], ref["peer_probes"]), (0, 9))
        self.assertEqual((own["solo_probes"], own["peer_probes"]), (9, 0))
        self.assertEqual(ref["probe_bytes"], own["probe_bytes"])
        self.assertGreater(ref["probe_bytes"], 0)

    def test_matching_payload_excludes_serialization(self):
        online = costs.expense("inventory", 1536, "uniform")
        direct = costs.expense("inventory", 1536, "direct")
        frozen = costs.expense("inventory", 1536, "fixed_stable")
        teacher = costs.expense("inventory", 1536, "nine")
        self.assertEqual(online["solo_payload"], direct["solo_payload"])
        self.assertEqual(online["format_bytes"], 68)
        self.assertEqual(direct["format_bytes"], 0)
        self.assertEqual(frozen["solo_payload"], 72 + direct["solo_payload"])
        self.assertEqual(teacher["solo_payload"], 8 * online["inference_bytes"])
        self.assertEqual(teacher["inference_bytes"], 9 * online["inference_bytes"])
        self.assertEqual(len(costs.matrix().splitlines()), 199)


if __name__ == "__main__":
    unittest.main()
