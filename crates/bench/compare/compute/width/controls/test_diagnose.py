"""Post hoc diagnostics keep the frozen measurements and decisions intact."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import diagnose
import forecast
import panels
import review
import score


class Checks(unittest.TestCase):
    def test_lock(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root / "choice.tsv"
            source.write_text("Global\tT16\n")
            original = review.digest(source)
            with self.assertRaises(ValueError):
                diagnose.companion(root, source, "0" * 64, True)
            self.assertFalse((root / "transfer.tsv").exists())
            self.assertEqual(diagnose.companion(root, source, original, True), "T16")
            source.write_text("Global\tU0\n")
            with self.assertRaises(ValueError):
                diagnose.companion(root, source, None, False)

    def test_actual_indices(self):
        self.assertEqual(diagnose.locate(1), ("blind-a", 2))
        self.assertEqual(diagnose.locate(64), ("blind-a", 1))
        self.assertEqual(diagnose.locate(128), ("blind-b", 0))
        self.assertEqual(diagnose.locate(255), ("blind-b", 127))
        self.assertEqual(len(set(map(diagnose.locate, range(256)))), 256)

    def test_numeric_ties(self):
        data = panels.Data()
        c = ("lake8", 32, 1)
        for code, ds in (("T16", [1e-17, 2e-17]), ("R16", [0.0, 0.0])):
            m = data.get(c, code)
            m.losses.extend([ds[j // 8 % 2] for j in range(2048)])
            m.actions.extend([0] * 2048)
        self.assertEqual(diagnose.status(data, c, "R16", "T16", True), "constant")
        self.assertEqual(diagnose.status(data, c, "R16", "R4", True), "same")
        self.assertEqual(
            forecast.evaluate(data.get(c, "R16"), data.get(c, "T16"))[-2:], (1.0, 1.0)
        )
        self.assertNotEqual(data.get(c, "T16").losses[0], 0.0)

    def test_three_or_four_pools(self):
        c = ("stock", 32, 1)
        data = panels.Data()
        a, b = [data.get(c, name) for name in ("R32", "T16")]
        a.losses.extend([0.0] * 2048)
        b.losses.extend([0.01] * 2048)
        for j in (0, 8, 16):
            a.losses[j] = 0.1
        first = score.contrast(data, c, "R32", "T16", True)
        self.assertEqual(first[-3:], (1, 1, 1))
        a.losses[24] = 0.1
        second = score.contrast(data, c, "R32", "T16", True)
        self.assertEqual(second[-3:], (1, 0, 0))
        self.assertEqual(diagnose.together(("better", "point")), "point")
        self.assertEqual(diagnose.together(("same", "pass")), "pass")
        self.assertEqual(diagnose.together(("pass", "outside")), "outside")

    def test_signs(self):
        self.assertEqual(forecast.sign_p(0, 0), 1.0)
        self.assertEqual(forecast.sign_p(2, 2), 1.0)
        self.assertEqual(forecast.sign_p(0, 7), 1 / 64)
        self.assertEqual(forecast.sign_p(1, 6), forecast.sign_p(6, 1))
        self.assertTrue(3.8 < forecast.quantile(446) < 4.1)


if __name__ == "__main__":
    unittest.main()
