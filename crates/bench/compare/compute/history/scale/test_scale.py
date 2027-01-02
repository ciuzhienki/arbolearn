"""Offline tests of eligibility, paired inference, and archive boundaries."""

import math
import tempfile
import unittest
from pathlib import Path

import audit_scale as audit
import pilot
import scale_data as data
import scale_effects as stats
import verify_scale as verify


class TestSelection(unittest.TestCase):
    def test_commitment_and_streams(self):
        roots = data.roots()
        self.assertEqual(list(roots), list(data.PANELS))
        self.assertTrue(set(roots.values()).isdisjoint(pilot.PILOT.values()))
        self.assertTrue(
            set(data.independent.TARGETS).isdisjoint(data.independent.SITES)
        )

    def test_ranking_with_separate_noise_guard(self):
        original = pilot.Summary(0.0, 0.0, 0.0, 0.1, 0.0, 0.0)
        candidates = [original] * 63
        candidates[12] = original._replace(rate=0.01, outside=-0.00051)
        candidates[21] = original._replace(rate=0.05, smooth_rate=0.011)
        candidates[9] = original._replace(rate=0.08)
        candidates[56] = original._replace(rate=0.06)
        candidates[48] = original._replace(rate=0.04)
        selected = data.control(candidates, 140)
        self.assertEqual(selected, (0, 9, 48, 56, 47, 11, 12, 55))
        self.assertEqual(data.control(candidates, 280)[-1], 59)

    def test_empty_eligible_class_retains_failure(self):
        original = pilot.Summary(0.0, 0.0, 0.0, 0.1, 0.0, 0.0)
        candidates = [original] * 54 + [original._replace(value=-0.00051)] * 9
        candidates[58] = candidates[58]._replace(rate=0.03)
        self.assertEqual(pilot.choice(candidates, "M"), (58, False))
        self.assertTrue(
            pilot.guards(original._replace(value=-0.0005, outer_rate=0.01), original)
        )

    def test_smooth_world_removes_local_effect(self):
        row = data.Row("debug", "ramp", 0, (998, 101, 102), 140, bytes(21), {})
        first = verify.law(row, row.center, False)
        second = verify.law(row, row.center, True)
        for k, ((p, r, b), (q, s, c)) in enumerate(zip(first, second, strict=True)):
            self.assertAlmostEqual(abs(p - q), 0.12 * abs(k % 3 - 1))
            self.assertEqual((r, b), (s, c))
        x = 0.0 if row.center >= 0.5 else 1.0
        self.assertEqual(verify.law(row, x, False), verify.law(row, x, True))

    def test_tiny_likelihoods_have_finite_normalized_mass(self):
        fit = verify.Model.__new__(verify.Model)
        fit.xs = data.independent.SITES
        fit.n = [10] * 21
        fit.signal = [0.8 * (-1) ** i for i in range(21)]
        fit.widths = {}
        evidence, values = fit.fits(0.035, 0.10)
        self.assertLess(evidence, -745)
        self.assertTrue(math.isfinite(evidence) and all(map(math.isfinite, values)))


class TestLimits(unittest.TestCase):
    def test_exact_binomial(self):
        for k in (0, 1, 7, 16, 19):
            p = stats.upper(k, 20)
            cdf = sum(
                math.comb(20, i) * p**i * (1 - p) ** (20 - i) for i in range(k + 1)
            )
            self.assertAlmostEqual(cdf, stats.ALPHA, places=13)
        self.assertEqual(stats.upper(20, 20), 1.0)
        with self.assertRaises(ValueError):
            stats.limits(6, 8, 12)

    def test_risk_direction(self):
        self.assertEqual(
            stats.discordant([0.01, 0.15, 0.10, 0.08], [0.0, 0.1, 0.02, 0.20]),
            (1, 1, 1, 1),
        )
        lo, hi = stats.limits(164, 492, 16384)[-2:]
        self.assertAlmostEqual(lo, 0.0127182621769, places=11)
        self.assertLess(stats.limits(250, 500, 16384)[-2], 0.01)
        back = stats.limits(492, 164, 16384)
        self.assertAlmostEqual(back[-1], -lo)
        self.assertAlmostEqual(back[-2], -hi)

    def test_conjunctive_thresholds(self):
        self.assertEqual(
            stats.gates("all", 0.0, 0.01, 0.0101, 0.02, [0.01, 0.01]), (1, 1, 0, 0)
        )
        self.assertEqual(
            stats.gates("all", None, None, 0.01, 0.02, [0.01, 0.01]), (0, 0, 0, 0)
        )
        self.assertEqual(
            stats.gates("all", 0.0, 0.01, 0.011, 0.02, [0.0, 0.02]), (1, 0, 0, 0)
        )
        self.assertEqual(
            stats.gates("smooth", -0.0005, 0.001, -0.01, 0.0, [0.0, 0.0]), (0, 0, 0, 0)
        )
        self.assertEqual(
            stats.gates("outside", -0.0006, -0.00051, -0.015, -0.012, [0.0, 0.0]),
            (0, 0, 1, 1),
        )

    def test_zero_discordance_is_not_exact_equality(self):
        lower, upper = stats.limits(0, 0, 16384)[-2:]
        self.assertLess(lower, 0.0)
        self.assertGreater(upper, 0.0)
        self.assertAlmostEqual(lower, -upper)


class TestRecords(unittest.TestCase):
    def test_compact_tables_on_two_paired_panels(self):
        from unittest.mock import patch

        groups = {}
        flags = {}
        for family, b in stats.SETTINGS:
            sample = groups[family, b] = stats.Sample()
            flags[b, "M"] = True
            for panel in ("a", "b"):
                for i in range(2):
                    sample.keys.append((panel, i, "wide" if i else "narrow"))
                    sample.outer.append(30 + i)
                    for m in data.METHODS:
                        for k in range(8):
                            sample.table[m, k].append(0.04 + i * 0.01)
                        for k in range(5):
                            sample.positions[m, k].append(k)
        with patch.dict(stats.PANELS, {"a": 2, "b": 2}):
            tables = stats.summarize(groups, flags)
        self.assertEqual(len(tables["contrasts.tsv"].splitlines()), 25)
        self.assertEqual(len(tables["matrix.tsv"].splitlines()), 97)
        self.assertEqual(len(tables["diagnostics.tsv"].splitlines()), 133)
        self.assertEqual(len(tables["cases.tsv"].splitlines()), 25)

    def test_incomplete_archive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                audit.inventory(p)
            for name in (*data.FILES, "extra"):
                (p / name).touch()
            with self.assertRaises(ValueError):
                audit.inventory(p)

    def test_bad_action_or_score_rejected(self):
        args = [0, 1.0, 0.1, 1.0, 0.1, 1, 1, 0.32, 7, bytes([0x24]) * 63]
        body = data.ROW.pack(*args)
        decoded = data.decode(body, [0], True)[0]
        self.assertEqual(decoded.actions()[:4], bytes([0, 1, 2, 0]))
        for j, v in (
            (0, 1),
            (1, math.nan),
            (7, 0.05),
            (8, 252),
            (9, bytes([255]) * 63),
        ):
            changed = list(args)
            changed[j] = v
            with self.assertRaises(ValueError):
                data.decode(data.ROW.pack(*changed), [0], True)

    def test_duplicate_method_must_match(self):
        one = data.ROW.pack(0, 1.0, 0.1, 1.0, 0.1, 0, 0, 0.1, 0, bytes(63))
        two = data.ROW.pack(0, 1.0, 0.1, 1.0, 0.1, 0, 0, 0.1, 0, bytes([1]) * 63)
        with self.assertRaises(ValueError):
            data.decode(one + two, [0, 0], False)


if __name__ == "__main__":
    unittest.main()
