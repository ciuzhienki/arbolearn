"""Independent input replay, support and exposure checks."""

import csv
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import leaf_audit as study
from leaf_cross import POLICIES, SEARCHES, paired


class Audit(unittest.TestCase):
    def test_fall_resets_and_does_not_hide_the_reward_label(self):
        self.assertEqual(len(study.FALL), 33)
        self.assertEqual(study.outcomes(36, 0), ((36, False), (24, False), (36, True)))
        self.assertNotIn((36, 3), study.FALL)
        self.assertEqual(study.FALL[28, 1], 2)

    def test_unreachable_risk_is_excluded_even_when_policy_contains_it(self):
        policy = list("3" * 37 + "x" * 11)
        policy[25] = "2"
        self.assertEqual(study.exposed(policy), set())
        policy[24] = "1"
        self.assertIn((25, 2), study.exposed(policy))
        policy[36] = "0"
        self.assertIn((36, 0), study.exposed(policy))

    def test_rare_events_match_both_fitted_streams(self):
        for seed, edge, model, other in (
            (9300037, (36, 0), "B", 5),
            (9300075, (36, 1), "A", 5),
            (9301123, (36, 0), "A", 4),
            (9301247, (28, 1), "A", 3),
        ):
            counts = study.cliff_counts(seed)
            self.assertEqual(counts[model][edge], 0)
            self.assertEqual(counts["B" if model == "A" else "A"][edge], other)

    def test_contract_scores_and_common_support_are_independent_checks(self):
        seed = 9300000
        rates, _ = study.inputs(seed, "Contracts")
        run = SimpleNamespace(
            moves=dict.fromkeys(POLICIES, "000000000"),
            scores=dict.fromkeys(POLICIES, 9 * rates[0]),
            visited=1,
        )
        cell = {("A", "s", 8): run}
        self.assertLessEqual(study.contracts(seed, cell), 1e-12)
        run.visited = 8
        with self.assertRaisesRegex(ValueError, "support"):
            study.contracts(seed, cell)
        run.scores["x"] += 0.01
        with self.assertRaisesRegex(ValueError, "return"):
            study.contracts(seed, cell)

    def test_one_changed_raw_row_is_detected_before_aggregation(self):
        key = (9300, "Lake", 9300000)
        cell = {
            k: SimpleNamespace(scores=dict.fromkeys(POLICIES, 0.0), raw=b"test\n")
            for k in SEARCHES
        }
        _, loss = paired(cell)
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(["panel", "task", "seed", *loss])
        writer.writerow([*key, *loss.values()])
        stream.seek(0)
        cell[SEARCHES[0]].raw = b"changed\n"
        with self.assertRaisesRegex(ValueError, "changed fit"):
            study.audit({key: cell}, stream)


if __name__ == "__main__":
    unittest.main()
