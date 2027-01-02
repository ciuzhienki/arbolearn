"""Check the arithmetic, data boundaries, and timing gates without archived data."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import decode
import metrics
import review
import run


class Margins(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(metrics.rank(), 8)
        self.assertAlmostEqual(metrics.upper(0), 1 - (0.05 / 8) ** (1 / 32))
        self.assertEqual(metrics.upper(32), 1)
        p = metrics.upper(1)
        self.assertAlmostEqual((1 - p) ** 32 + 32 * p * (1 - p) ** 31, 0.05 / 8)
        with self.assertRaises(ValueError):
            metrics.upper(33)

    def test_group_exposure(self):
        for mask in range(16):
            live = [i for i in range(4) if mask & (1 << i)]
            for row in range(4):
                expected = row in live and len(live) > 1 and (row ^ 1) not in live
                self.assertEqual(metrics.exposed(mask, row), expected)
        b = "00000000"
        c = "3f800000"
        batches = [
            decode.batch([b, "5", b * 4, c + b * 3], "lake"),
            decode.batch([b, "1", b * 4, b * 4, c], "lake"),
        ]
        self.assertEqual(
            metrics.labels([SimpleNamespace(seed="1", batches=batches)]),
            [3, 0, 1, 1, 0, 0, 1, 1, 1, 3, 2, 1, 1, 0, 1],
        )
        with self.assertRaisesRegex(ValueError, "padding"):
            decode.batch([b, "1", b * 4, b * 4], "lake")
        with self.assertRaisesRegex(ValueError, "terminal"):
            decode.batch([b, "0", b * 4, b * 3 + c], "lake")
        with self.assertRaisesRegex(ValueError, "control"):
            decode.batch([b, "1", b * 4, b * 4, c], "control")
        with self.assertRaisesRegex(ValueError, "float"):
            decode.words("7f800000", 1)

    def test_ties_and_an_action_change(self):
        self.assertEqual(metrics.gap((1,)), (0, math.inf, False))
        self.assertTrue(metrics.gap((0, 2**-20))[2])
        self.assertFalse(metrics.gap((0, 2**-19))[2])
        tied = "3f800000" * 2
        changed = "000000003f800000"
        raw = tied + changed + tied + tied
        sample = SimpleNamespace(
            seed="1", panel="D", scores=[(8, 0, raw)], menus=["30"]
        )
        common, data, failures = metrics.policies([sample])
        self.assertEqual(common, [1, 1, 1, 0, 1])
        self.assertEqual(data["pair"], [1, 1, 1, 1.0])
        self.assertEqual(data["full"], [0, 1, 0, 0.0])
        self.assertEqual(failures, [["D", "1", 8, 0, "3", "0", "pair", 0.0, 1.0]])

    def test_repeat_direction_and_gate(self):
        cases = [
            SimpleNamespace(
                times=[1000, 905, 1200, 1000],
                offset=i % 16,
                task="lake",
                seed=str(i),
                panel="A" if i < 16 else "B",
            )
            for i in range(32)
        ]
        self.assertEqual(metrics.timing(cases, 2, True)[0], "material")
        self.assertEqual(metrics.timing(cases, 2, False)[0], "descriptive")
        self.assertEqual(metrics.timing(cases, 3, True)[0], "unresolved")
        with self.assertRaisesRegex(ValueError, "timing order"):
            metrics.timing(cases[1:] + cases[:1], 2, True)
        with self.assertRaisesRegex(ValueError, "timing order"):
            metrics.timing(cases[:16] * 2, 2, True)
        for case in cases[:16]:
            case.times[:2] = [905, 1000]
        self.assertEqual(metrics.timing(cases, 2, True)[0], "descriptive")

    def test_frozen_seed_count(self):
        self.assertEqual([len(x) for x in run.groups().values()], [1, 1, 16, 16])

    def test_missing_or_partial_archive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "records"
            with self.assertRaisesRegex(ValueError, "missing"):
                review.review(path)
            path.mkdir()
            for arch in run.ARCHES:
                for panel in run.PANELS:
                    if arch == "x86_64" and panel == "B":
                        continue
                    (path / f"{arch}-{panel}.txt").write_text("")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review.review(path)
            (path / "x86_64-B.txt").write_text("truncated")
            with self.assertRaisesRegex(ValueError, "changed"):
                review.review(path)
            with self.assertRaisesRegex(ValueError, "partial"):
                decode.decode(path, "x86_64", "B")


if __name__ == "__main__":
    unittest.main()
