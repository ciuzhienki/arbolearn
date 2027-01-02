"""Synthetic fixtures only. No timing archive is needed."""

import unittest
from fractions import Fraction as F

from recompute import analyze, parse, signs


def fixture():
    yield "work\ta0-dense-0\t64\t256\t33\t1\t1\t1\t0\t128\t2059\t128\t128\t0000000000000001"
    for r in range(1, 4):
        yield f"serial\ta0-dense-0\t{r}\t15\t20\t0"
    for r in range(1, 13):
        old, local = ((10, 20), (20, 60), (100, 110), (1000, 1000))[r % 4]
        for j in range(3):
            mode = ("resident", "warm", "upload")[(j + r) % 3]
            yield f"pair\ta0-dense-0\t{r}\t{j}\t{mode}\t{(r + j) % 2}\t{old}\t{local}"


class AuditTests(unittest.TestCase):
    def test_signs_and_ties(self):
        _, interval, counts = signs([[F(17, 20)]] * 8)
        self.assertEqual(counts, [1, 256])
        for x in interval:
            self.assertAlmostEqual(x, 0.85)
        # With four positive and four negative equal logs, 70 assignments tie.
        _, _, counts = signs([[F(1, 2)]] * 4 + [[F(2)]] * 4)
        self.assertEqual(counts[0], 163)

    def test_interval_inversion(self):
        groups = [[F(1), F(2 ** (2 * j))] for j in range(1, 9)]
        _, (lo, hi), counts = signs(groups)
        self.assertEqual(counts, [256, 256])
        # For log base two, the sixth lowest crossing is the mean of 1, 2, 4.
        self.assertAlmostEqual(lo, 2 ** (7 / 3))
        self.assertAlmostEqual(hi, 2 ** (20 / 3))
        with self.assertRaises(ValueError):
            signs(groups[:-1])

    def test_ratio_before_median(self):
        values, _ = parse(fixture(), {"a0-dense-0": 0}, 12)
        self.assertEqual(len(values), 3)
        for overall, *_ in values.values():
            self.assertEqual(overall, F(31, 20))

    def test_thresholds_and_excluded_stress(self):
        data = {("a0-zero-0", "warm"): (F(500),) * 3}
        controls = {"dense": F(21, 20), "flat": F(21, 20), "tail": F(11, 10)}
        for signal in (*controls, "island", "shift", "sparse"):
            for panel in "ab":
                for j in range(8):
                    name = f"{panel}{j}-{signal}-0"
                    data[name, "resident"] = (controls.get(signal, F(17, 20)),) * 3
                    data[name, "warm"] = (F(21, 20),) * 3
                    data[name, "upload"] = (F(99, 100),) * 3
        stats = analyze(data, 0)
        self.assertEqual(stats["n"], 48)
        self.assertEqual(stats["panels"], {"a": 0.85, "b": 0.85})
        self.assertTrue(stats["primary_pass"])
        self.assertEqual(stats["tests"]["1.0"]["adjusted"], 2 / 256)
        self.assertEqual(stats["tests"]["0.85"]["p"], 1)
        self.assertEqual(stats["controls"]["warm"]["n"], 96)
        self.assertTrue(all(x["point_pass"] for x in stats["controls"].values()))

    def test_missing_duplicate_order_and_cpu_gap(self):
        rows = list(fixture())
        for bad in (
            rows[:-1],
            rows + rows[-1:],
            [line.replace("upload\t0\t", "upload\t1\t") for line in rows],
            [rows[0], rows[1][:-1] + "1e-10", *rows[2:]],
        ):
            with self.assertRaises(ValueError):
                parse(bad, {"a0-dense-0": 0}, 12)


if __name__ == "__main__":
    unittest.main()
