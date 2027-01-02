"""Counterexamples for the frozen quality, timing, and coverage rules."""

import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from cost import relative, stats
from decisions import ALPHA, BOUNDS, COUNT, FLAGS, GRID, INTS, check, failures, limit
from ledger import Ledger
from plan import PAGES, devices


def example(**changes):
    r = dict.fromkeys([*INTS, *FLAGS, *BOUNDS], 0)
    r.update(
        method="newton",
        status="checked",
        path="Prepared",
        horizon=2048,
        batch=COUNT,
        strict=1,
        policy=1,
        reference_strict=1,
        reference_policy=1,
        reference_calibrated=1,
        probability_ok=1,
        serial_error=0,
        serial=0,
        root=0,
        regret=0,
        hard=0,
        gain=0,
        loss=0,
        value_error=0,
        gap_error=0,
        probability_error=0,
        worst_gap=0,
        remaining=0,
    )
    return check({k: str(v) for k, v in (r | changes).items()})


def timings(before, after):
    data = Ledger()
    for page in PAGES:
        order = {(i, s.method): k for i, k, s in devices()}
        for i in range(4):
            first = order[i, "newton"] < order[i, "full"]
            for name, ns in (
                ("newton", (before if first else after)[page]),
                ("full", 100),
            ):
                key = "resident" if name == "full" else "chronological"
                data.device[2048, 1, page, i, name] = {
                    "slot": order[i, name],
                    "times": {
                        key: {"wall_ns": [1, ns, ns, ns, 999], "group_ns": 3 * ns}
                    },
                }
    return relative(data, 2048, 1, "newton", "chronological")


class Review(unittest.TestCase):
    def test_upper_limits_rounded_out(self):
        self.assertEqual(
            ALPHA * 18,
            Fraction(1, 20) - Fraction(1024 * 2336 + 1024 * 1023 // 2, 2**64),
        )
        for k in [0, 1, 2, 3]:

            def cdf(i, k=k):
                return Fraction(
                    sum(
                        math.comb(COUNT, j) * i**j * (GRID - i) ** (COUNT - j)
                        for j in range(k + 1)
                    ),
                    GRID**COUNT,
                )

            p = round(GRID * limit(k))
            self.assertLessEqual(cdf(p), ALPHA)
            self.assertGreater(cdf(p - 1), ALPHA)
        self.assertEqual(limit(COUNT), 1)
        with self.assertRaises(ValueError):
            limit(COUNT + 1)

    def test_label_includes_six_settings(self):
        sample = [
            {
                "label": i,
                "strict_failed": i < 3 and j < 2,
                "observed_strict": i == 0 and not j,
            }
            for i in range(COUNT)
            for j in PAGES
        ]
        self.assertEqual(
            failures(sample, "strict"),
            {"failed": 3, "observed": 1, "proof_only": 2, "limit": limit(3)},
        )
        with self.assertRaisesRegex(ValueError, "groups"):
            failures(sample[:-1], "strict")

    def test_observed_and_bound(self):
        self.assertFalse(example()["observed_strict"])
        fail = {"strict": 0, "strict_failed": 1}
        self.assertFalse(example(value_bound=0.0001, **fail)["observed_strict"])
        self.assertTrue(
            example(probability_error=0.00011, probability_ok=0, **fail)[
                "observed_strict"
            ]
        )
        # Rounded threshold equality fails the inward certificate test.
        r = example(execution_bound=0.2048, policy=0, policy_failed=1, **fail)
        self.assertFalse(r["observed_policy"])
        self.assertEqual(r["policy_failed"], 1)
        with self.assertRaisesRegex(ValueError, "threshold flag"):
            example(uncertain=1)
        with self.assertRaisesRegex(ValueError, "certificate conflict"):
            example(value_error=1e-6)
        with self.assertRaises(ValueError):
            example(gap_error=math.nan)

    def test_relative_order_is_separate_from_pages(self):
        exact = [75] * 5 + [99]
        verdict = timings(exact, exact)
        self.assertEqual(verdict["latency_ratio"], 0.75)
        self.assertEqual(verdict["pages_at_target"], 5)
        self.assertEqual(verdict["primary_pass"], 1)
        self.assertEqual(
            timings([75] * 4 + [76] * 2, [75] * 4 + [76] * 2)["primary_pass"], 0
        )
        opposite = timings([60] * 6, [80] * 6)
        self.assertEqual(opposite["pages_at_target"], 6)
        self.assertEqual(opposite["primary_pass"], 0)
        self.assertEqual(timings([80] * 6, [60] * 6)["primary_pass"], 0)

    def test_report_all_calls_and_nearest_rank_tail(self):
        r = stats(128, 1, "full", "host", list(range(120, 0, -1)))
        self.assertEqual(r["p95_us"], 0.114)
        self.assertEqual(r["median_us"], 0.0605)
        self.assertEqual(r["calls"], 120)
        self.assertEqual(r["decisions_s"], r["chains_s"] * 256)

    def test_missing_or_partial_timing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            with self.assertRaises(FileNotFoundError):
                Ledger().parse(log)
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "incomplete start"):
                Ledger().parse(log)
            log.write_text("{}")
            with self.assertRaisesRegex(ValueError, "truncated record"):
                Ledger().parse(log)


if __name__ == "__main__":
    unittest.main()
