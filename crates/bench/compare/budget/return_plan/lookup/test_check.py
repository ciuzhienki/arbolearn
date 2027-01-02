"""Keep the original stream, paired ratios, and counterexamples reproducible."""

import os
import sys
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from check import CALLS, CASES, ORDERS, PACKED, ROUNDS, archive, expand, read, table

ROOT = Path(__file__).resolve().parents[6]
RESULTS = ROOT / "docs/performance/returns/search-plan/lookup"


REVIEW = bool(os.environ.get("ARBOLEARN_REVIEW_TREE"))
if __name__ == "__main__" and "--archive" in sys.argv:
    REVIEW = True
    sys.argv.remove("--archive")


@unittest.skipUnless(REVIEW, "published lookup timings require --archive")
class LookupArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = RESULTS / "pairs.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Restore {path} for --archive")

    def test_published_archive_and_table(self):
        self.assertEqual(len(archive(RESULTS)), 12)

    def test_reject_edits_even_when_the_rounded_median_is_unchanged(self):
        lines = (RESULTS / "pairs.csv").read_text().splitlines()
        fields = lines[1].split(",")
        fields[3] = str(int(fields[3]) + 1)
        lines[1] = ",".join(fields)
        with (
            patch.object(Path, "open", return_value=StringIO("\n".join(lines))),
            self.assertRaisesRegex(ValueError, "original run"),
        ):
            archive(RESULTS)
        with (
            patch.object(Path, "read_text", return_value=""),
            self.assertRaisesRegex(ValueError, "published rows"),
        ):
            archive(RESULTS)


class Lookup(unittest.TestCase):
    def test_pair_before_taking_medians_and_exclude_ties(self):
        # Both individual medians are 55. Paired ratios are 5, 10, 0.05 and 1.
        blocks = [
            {"O": a * CALLS, "C": a * CALLS, "S": a * CALLS, "N": b * CALLS}
            for a, b in [(2, 10), (10, 100), (100, 5), (500, 500)]
        ]
        self.assertEqual(
            list(table({"sample": blocks})),
            ["| `sample` | 55.00 | 1.000 | 1.000 | 3.000 | 3.000 | 1 | 10.000 |"],
        )

    def test_reject_incomplete_blocks_and_mismatched_work(self):
        if REVIEW:
            with (RESULTS / "pairs.csv").open() as source:
                rows = list(expand(source))
        else:
            packed = [
                f"{case},{pair},{ORDERS[(pair + i) % 4]},1,2,3,4,{CALLS}"
                for pair in range(ROUNDS)
                for i, case in enumerate(CASES)
            ]
            rows = list(expand([PACKED, *packed]))
        self.assertEqual(tuple(read(rows)), CASES)
        for bad in (rows[:-1], rows + rows[-1:], rows[:2] + rows[1:2] + rows[3:]):
            with self.assertRaises(ValueError):
                read(bad)
        for column, value in enumerate(("other", "1", "unknown", "3", "0", "1")):
            first = rows[1].strip().split(",")
            first[column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                read([rows[0], ",".join(first), *rows[2:]])


if __name__ == "__main__":
    unittest.main()
