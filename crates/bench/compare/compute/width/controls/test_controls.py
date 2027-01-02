"""Check the controls with small synthetic cases and no measurement archive."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import panels
import review
import score


class Checks(unittest.TestCase):
    def test_caps(self):
        self.assertEqual(panels.aliases("dispatch", 32)["Ra"], "R8")
        self.assertEqual(panels.aliases("stock", 128)["Ua"], "U32")
        self.assertEqual(panels.aliases("lake8", 32)["G4"], "G16")
        self.assertEqual(panels.aliases("dispatch", 128)["Qa"], "Qa")
        self.assertEqual(panels.aliases("stock", 32)["V0"], "V0")

    def test_dispatch(self):
        a = list(panels.dispatch(91))
        self.assertEqual(len(a), 8)
        self.assertEqual(a, list(panels.dispatch(91)))
        self.assertNotEqual(a, list(panels.dispatch(92)))
        self.assertTrue(
            all(
                len(q) == 48 and min(q) >= -0.125 * 3.439 and max(q) <= 0.625 * 3.439
                for _, _, q in a
            )
        )

    def test_charges(self):
        x = panels.root("R 0 4 1 1 1 2 1 1 0,2 1,2 1,0", (0, 4, (1.0, 0.0)))
        m = panels.Metrics()
        m.log("1,1,3,2,3,1,3", x, 2, 4, 0)
        self.assertEqual((m.visits, m.rows, m.hits), (4, 4, 0))
        for s in ("1,1,5,2,3,1,3", "1,1,3,2,1,1,3", "1,1,3,2,3,1,2"):
            with self.assertRaises(ValueError):
                m.log(s, x, 2, 4, 0)

    def test_shortlist(self):
        dev = panels.Data()
        val = panels.Data()
        cell = ("stock", 128, 1)
        for group in (dev, val):
            group.span["stock"].append(1.0)
            for name in set(panels.aliases("stock", 128).values()):
                group.get(cell, name).losses.append(0.0)
        dev.get(cell, "T16").losses[0] = 1.0
        self.assertEqual(score.select(dev, val, [cell]), "T16")
        val.get(cell, "T16").losses[0] = 1.0
        self.assertEqual(score.select(dev, val, [cell]), "G0")

    def test_limits(self):
        self.assertLess(score.precise(3, 256), 0.05)
        self.assertGreater(score.precise(4, 256), 0.05)
        self.assertAlmostEqual(score.precise(0, 256), 1 - score.ALPHA ** (1 / 256))
        self.assertTrue(3.08 < score.critical(256) < 3.14)
        self.assertTrue(math.isclose(score.precise(256, 256), 1.0))

    def test_alias_or_observed_tie(self):
        data = panels.Data()
        cell = ("lake8", 32, 0)
        for name in ("T16", "R16"):
            m = data.get(cell, name)
            m.losses.extend([0.0] * 2048)
            m.rows = 2048 * 33
        same = score.contrast(data, cell, "T16", "T4", True)
        equal = score.contrast(data, cell, "T16", "R16", True)
        self.assertEqual(same[-3:], (1, 1, 0))
        self.assertEqual(equal[-3:], (1, 0, 0))

    def test_changed_records(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "sample"
            review.emit(file, "123", True)
            with self.assertRaises(ValueError):
                review.emit(file, "456", False)
            with self.assertRaises(FileExistsError):
                review.emit(file, "456", True)


if __name__ == "__main__":
    unittest.main()
