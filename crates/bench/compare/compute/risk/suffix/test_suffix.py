# usage: python3 -BS test_suffix.py
"""Check the suffix accounting, selection, and exact tests without any archives."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analysis import FIXED, choose, exact, upper
from confirm import Study, evidence
from residual import describe
from sample_paths import main


def power(base, introduced):
    """Sum the panel multinomials for the three severe-case conditions."""
    n = 768

    def mass(count, k, p):
        return math.comb(count, k) * p**k * (1 - p) ** (count - k)

    def within(k, x):
        return mass(n - k, x, 0.5 * base / (1 - introduced))

    result = 0.0
    for i in range(3):
        for j in range(3 - i):
            first = next(r for r in range(24) if exact(i + j, r) <= 0.025)
            passes = (1 - sum(within(i, x) for x in range(i + 1))) * (
                1 - sum(within(j, y) for y in range(j + 1))
            )
            misses = sum(
                within(i, x) * within(j, y)
                for x in range(i + 1, first)
                for y in range(j + 1, first - x)
            )
            result += (
                (passes - misses) * mass(n, i, introduced) * mass(n, j, introduced)
            )
    return result


class Suffix(unittest.TestCase):
    def test_the_first_skill_runs_until_a_fall_or_the_goal(self):
        before = ("1" * 15 + "333", -250)
        after = ("1" * 15 + "000", -24)
        paths = ["e1f0f101", "f1g0g1h0h1i0"]
        self.assertEqual(
            describe(before, after, paths),
            (("removed", 15), (1, True, False, True, False)),
        )
        for policy in ("0" + "3" * 17, "1" * 17 + "3", "1" * 18):
            with self.assertRaises(ValueError):
                describe((policy, -250), after, paths)

    def test_hidden_fall_is_observable_at_a_later_start(self):
        observations = list(evidence("e1f0f101/f1g0g1h0h1i0/"))
        self.assertEqual(observations[14], (1, 1, 0, 0))
        self.assertEqual(observations[15], (1, 0, 1, 1))
        self.assertEqual(observations[16], (0, 0, 1, 0))
        self.assertEqual(observations[17], (0, 0, 1, 0))
        self.assertEqual(observations[0], (0, 0, 0, 0))

    def test_exact_sign_and_harm_thresholds(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(exact(0, 5), 1 / 32)
        self.assertEqual(exact(0, 6), 1 / 64)
        self.assertEqual(exact(1, 7), 9 / 256)
        self.assertAlmostEqual(upper(0, 1536), 1 - 0.025 ** (1 / 1536))
        self.assertLess(upper(2, 1536), 0.005)
        self.assertGreater(upper(3, 1536), 0.005)

    def test_power_is_sensitive_to_introduced_cases(self):
        for base, results in ((7 / 768, (69.14, 12.42)), (0.0037, (6.70, 0.45))):
            for rate, want in zip((0.0, 0.002), results, strict=True):
                self.assertEqual(round(100 * power(base, rate), 2), want)

    def test_fixed_winners_use_both_selection_panels_only(self):
        study = Study()
        for panel in ("development", "validation"):
            data = study.data[panel, 3, 96]
            for prefix in ("", "s"):
                for mode in FIXED:
                    data[prefix + mode].append((-24, 1, 0.2, 0, 1, 0))
            data["p"] = [(-24.5, 1, 0, 0, 1, 0)]
            data["s25"] = [(-21, 1, 0.1, 0, 1, 0)]
        refs, choices = choose(study.data)
        self.assertEqual(refs, {"": ("0", "p"), "s": ("25", "25")})
        self.assertEqual(len(choices.splitlines()), 11)

    def test_missing_archive_and_changed_selection_fail(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                Study().load_paths(
                    folder, {"development": 111}, None, None, {"development": (45, 1)}
                )
            with (
                patch(
                    "sys.argv",
                    ["sample_paths.py", "--phase", "blind", "--records", tmp],
                ),
                patch("sample_paths.HERE", folder),
                patch("sample_paths.keys", return_value={"blind1": 3}),
                patch("subprocess.check_output", return_value=b"new"),
                patch("sample_paths.build") as build,
            ):
                (folder / "selection.tsv").write_bytes(b"sealed")
                with self.assertRaisesRegex(ValueError, "selection replay"):
                    main()
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
