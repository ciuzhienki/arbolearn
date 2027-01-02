"""Exercise clock boundaries, split isolation, cluster risks, and exact limits offline."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data
import program as p
import review as r


class TestRetention(unittest.TestCase):
    def test_schedule_endpoints(self):
        self.assertEqual(tuple(p.roots()), tuple(p.PANELS))
        for x, want in [(0.0, 169), (1 - 2**-53, 300)]:
            with patch.object(p.m, "draw", return_value=x):
                times = data.schedules(0, 0)
            self.assertEqual(times["S"], ((673,) * 5, want))
            self.assertEqual(times["L"], times["J"])
            self.assertEqual(times["J"], ((want,) * 5, want))

    def test_tuning_and_request_isolation(self):
        with patch.dict(p.PANELS, development=1):
            values = {
                (*key, s, i, a): [0.0]
                for key, s, i, a in itertools.product(
                    p.m.KEYS, p.MODES, range(10), range(8)
                )
            }
            k = p.m.KEYS[0]
            values[*k, "S", 4, 3] = [1.0]
            values[*k, "S", 9, 7] = [0.5]
            values[*k, "J", 4, 4] = [1.0 + 1e-11]
            values[*k, "L", 6, 2] = [9.0]
            values[*k, "L", 9, 2] = [19.0]
            selected, _ = p.tune(values)
            self.assertEqual(len(selected), 56)
            self.assertEqual(p.choice(selected, k, "L", "F"), (4, 3))
            self.assertEqual(p.choice(selected, k, "L", "K"), (6, 2))
            self.assertEqual(p.choice(selected, k, "L", "A"), (9, 7))
            self.assertEqual(p.choice(selected, k, "L", "U"), (8, 7))
            _, _, _, schedule, packet = next(p.jobs("validation", "fake", selected))
            self.assertEqual(len(packet), 105)
            self.assertTrue({4, 6, 7, 8, 9} <= set(schedule["L", 3]))
            self.assertNotIn(6, schedule["J", 3])

    def test_exact_bound(self):
        self.assertAlmostEqual(r.upper(0), 1 - r.TAIL ** (1 / 1024))
        self.assertLess(r.upper(2), 0.01)
        self.assertGreater(r.upper(3), 0.01)
        self.assertEqual(r.upper(1024), 1.0)
        for k in range(6):
            h = r.upper(k)
            direct = sum(
                math.comb(1024, i) * h**i * (1 - h) ** (1024 - i) for i in range(k + 1)
            )
            self.assertAlmostEqual(direct, r.TAIL, places=12)

    def test_duplicate_harms_count_once_per_seed(self):
        x = {
            (*key, mode, name): [0.01] * 1024
            for key, mode, name in itertools.product(p.m.KEYS, p.MODES, ("F", "M"))
        }

        def no_bootstrap(tests):
            return dict.fromkeys(tests, 0.0)

        for t in p.m.BUDGETS:
            x["dispatch", 2, t, "L", "F"][:2] = [-0.025, -0.025]
        with patch.object(r, "bootstrap", no_bootstrap):
            rows = r.gates(x)
            self.assertIn("dispatch\tL\t1024\t2", rows["risk.tsv"])
            self.assertIn("11\t11\tTrue", rows["decision.tsv"])
            x["dispatch", 3, 336, "L", "F"][2] = -0.03
            self.assertIn("11\t10\tFalse", r.gates(x)["decision.tsv"])

    def test_strata_and_absent_records(self):
        x = [[0.0, 2.0] * 512, [3.0] * 1024]
        mu, se, lo = r.combine(x)
        self.assertEqual(mu, 2.0)
        self.assertAlmostEqual(se, 0.5 / math.sqrt(1023))
        self.assertLess(lo, mu)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            r.inspect(Path(d))


if __name__ == "__main__":
    unittest.main()
