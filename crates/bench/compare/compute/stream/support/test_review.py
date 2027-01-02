# usage: python3 -BS test_review.py
"""Verify the gates, pairing, and decision statistics on synthetic inputs."""

import math
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import contrasts as c
import policies
from cohort import BUDGETS, HERE, TASKS


def fake(name, index, eligible):
    fixed = name + "F"
    return SimpleNamespace(
        outcomes={"x": name + "X", "y": name + "Y", "fixed": fixed},
        picks={"pooled": index, "repeated": index},
        eligible=eligible,
        anchor="fixed",
    )


class Significance(unittest.TestCase):
    def test_transfers_indices_without_peer_weights(self):
        a = fake("A", "x", {"x"})
        b = fake("B", "y", {"x", "y"})
        policies.exchange([a, b])
        self.assertEqual(a.outcomes["exchange_pooled"], "AY")
        self.assertEqual(b.outcomes["exchange_repeated"], "BX")
        self.assertEqual(a.outcomes["valid_exchange"], "AF")
        self.assertEqual(b.outcomes["valid_exchange"], "BX")

    def test_clustering_keeps_severity_when_means_cancel(self):
        mean = [0.06, -0.06, -0.05, 0.05] + [0] * (c.N - 4)
        reset = [-0.06, -0.06, 0, 0] + [0] * (c.N - 4)
        row = c.inference(mean, reset, 0.05, (0, 0))
        self.assertEqual(row["delta"], 0)
        self.assertEqual((row["severe"], row["severe_pairs"]), (2, 1))
        self.assertAlmostEqual(row["bottom5"], -0.11 / 52)
        self.assertFalse(row["gain"])
        self.assertEqual(c.delta(1e-10, 0), 0)
        self.assertEqual(c.location([0] * 512 + [-1]), ("b", 1))

    def test_bootstrap_rank_and_exact_risk_family(self):
        self.assertEqual((c.TESTS, c.PAIRS, c.CUTOFF), (44, 512, 113))
        self.assertAlmostEqual(c.upper(0), 1 - (0.05 / 44) ** (1 / 512))
        self.assertLess(c.upper(11), 0.05)
        self.assertGreater(c.upper(12), 0.05)
        self.assertAlmostEqual(c.intervals.critical(512, c.TAIL), 3.272939952)
        self.assertTrue(math.isclose(c.event_cdf(11, c.upper(11)), 0.05 / 44))

    def test_recommendations_require_all_fixed_comparisons(self):
        rows = {
            (t, n, *k): {"gain": 1, "harm": 0, "risk_upper": 0.01, "passes": 1}
            for t, n, k in product(TASKS, BUDGETS, c.COMPARISONS)
        }
        self.assertTrue(c.gates(rows).endswith("44\t0\t44\t44\t4\t4\t4\t4\t4\n"))
        rows["lake", 768, "pooled", "exchange"].update(passes=0, risk_upper=0.1)
        rows["inventory", 768, "repeated", "planner"].update(passes=0, risk_upper=0.1)
        self.assertTrue(c.gates(rows).endswith("44\t0\t42\t42\t3\t4\t3\t3\t3\n"))

    def test_both_panels_and_nonzero_variance_are_required(self):
        zeros = [0] * c.N
        varied = [0.1, 0.1, 0.2, 0.2] * (c.N // 4)
        for one in ([0.1] * c.N, zeros[:512] + varied[512:]):
            self.assertFalse(c.inference(one, zeros, 1, (0.01, 0.19))["gain"])
        self.assertTrue(c.inference(varied, zeros, 1, (0.01, 0.19))["passes"])
        self.assertTrue(
            c.inference([-g for g in varied], zeros, 1, (-0.19, -0.01))["harm"]
        )
        self.assertFalse(c.inference(varied, zeros, 1, (0, 0.19))["passes"])

    def test_missing_records_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    HERE / "review.py",
                    "--records",
                    Path(temp) / "absent",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing support records directory", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
