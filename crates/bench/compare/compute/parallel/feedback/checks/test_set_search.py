"""Independent checks of the vectorized, optional counterexample search."""

import sys
import unittest
from fractions import Fraction as F
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from set_label import label
from set_limits import limits


class Search(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("numpy") and find_spec("scipy"), "optional vectorized search"
    )
    def test_sparse_events_and_near_cancellation(self):
        import numpy as np
        from set_search import relative, tables

        cases = []
        for s in (F(1, 100), F(1, 2), F(999, 1000)):
            tiny = F(1, 10**9)
            p = (tiny, tiny, (1 - tiny * 2) / 8, (1 - tiny * 2) * 7 / 8)
            m = (F(1), s, (1 + s) / 2, s)
            for x in (m, (1 - tiny, s, m[2], s), (s, F(1), s, F(1))):
                cases.append((p, s, m, x))

        arrays = [np.array(v, dtype=float) for v in zip(*cases, strict=True)]
        masses, increments = tables(*arrays)
        ratios = relative(*arrays)
        for k, (p, s, m, x) in enumerate(cases):
            norm = sum(a * b for a, b in zip(p, m, strict=True))
            u = [a * b / norm for a, b in zip(p, m, strict=True)]
            for mask in range(1, 16):
                observed = {i: x[i] for i in range(4) if mask >> i & 1}
                mass, values = label(p, s, m, observed)
                self.assertAlmostEqual(masses[k, mask] / float(mass), 1.0, places=11)
                target = [float(v - a) for v, a in zip(values, u, strict=True)]
                np.testing.assert_allclose(
                    increments[k, mask] / masses[k, mask], target, atol=5e-12, rtol=1e-9
                )
            if m == x:
                self.assertEqual(ratios[k], 0)
            else:
                lo, hi = limits(p, s, m, x)
                self.assertLess(hi - lo, F(1, 10**12))
                self.assertAlmostEqual(ratios[k], float(lo), places=7)


if __name__ == "__main__":
    unittest.main()
