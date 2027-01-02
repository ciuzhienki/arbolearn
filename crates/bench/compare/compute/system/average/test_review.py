"""Check the timing protocol on synthetic pairs without loading or training a model."""

import tempfile
import unittest
from pathlib import Path

import review


def pairs():
    rows = [review.HEADER]
    for n in range(72):
        first = (n + n // 2) % 2
        for m in (first, 1 - first):
            duration = 1000 + m * 10 * ((n - 8) // 2)
            rows.append(
                "\t".join(map(str, (n, m, duration, duration, duration, 64 * duration)))
            )
    return rows


class TimingTests(unittest.TestCase):
    def test_median_and_exact_ranks(self):
        rows = review.summary("\n".join(pairs())).splitlines()
        self.assertEqual(len(rows), 7)
        self.assertEqual(
            rows[4].split("\t")[:6],
            ["ready", "3.000000", "3.465000", "15.500000", "9.000000", "22.000000"],
        )
        self.assertEqual(rows[5].split("\t")[1], "1.000000")

    def test_incomplete_and_misordered_inputs(self):
        rows = pairs()
        for bad in (
            rows[:-1],
            [*rows, rows[-1]],
            [rows[0], rows[2], rows[1], *rows[3:]],
            [*rows[:-1], "71\t1\t1\t2\t3\t0"],
        ):
            with self.assertRaises(ValueError):
                review.summary("\n".join(bad))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                review.review(folder)
            for name in (*review.FILES, "extra.tsv"):
                (folder / name).touch()
            with self.assertRaisesRegex(ValueError, "extra"):
                review.review(folder)


if __name__ == "__main__":
    unittest.main()
