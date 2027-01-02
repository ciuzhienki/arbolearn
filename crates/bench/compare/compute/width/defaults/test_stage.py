"""Offline controls for the grid, selection, and paid rows."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from records import CELLS, Board, Play, decision, deck, effective, jobs, panel
from stage import aliases, extension, passes, ranking, select


class Controls(unittest.TestCase):
    def test_aliases_and_required_baseline(self):
        self.assertEqual(effective("Ta", 11, 32), "T8")
        self.assertEqual(effective("Ta", 11, 128), "T16")
        self.assertEqual(effective("V4", 4, 32), "V16")
        self.assertEqual(len(set(aliases(CELLS))), 42)
        self.assertEqual(len(set(aliases(CELLS[:1]))), 35)
        tail = dict.fromkeys(CELLS, ("T16", "T8", "Ta", "T32"))
        self.assertEqual(len(deck(7, 32, tail)), 8)
        self.assertEqual(len(deck(10, 32, tail)), 12)
        self.assertEqual(len(deck(11, 32, None)), 146)
        self.assertEqual(len(next(jobs("dev", "fixture", None)).split()), 4)

    def test_default_tie_and_dev_shortlist(self):
        row = Play(0, 1, 1, 1, 1, 1, 2, 11, 0, 100, 2000)
        root = Board(0, 1, 2, {0: 1, 1: -1}, {key: row for key in deck(2, 1, None)})
        self.assertEqual(ranking([root], CELLS, ["T16", "G16"])[0][-1], "T16")
        choices, _ = select({"dev": [root], "validation": [root]})
        self.assertEqual(set(choices.values()), {"T16"})

    def test_extension(self):
        self.assertTrue(passes((0.02, 1.0, 1.0, 2.0), (0.01, 1.0, 1.0, 2.0)))
        self.assertTrue(passes((-0.01, 1.0, 1.0, 1.0), (-0.01, 1.0, 1.0, 0.95)))
        self.assertFalse(passes((0.02, 1.0, 1.021, 1.0), (0.04, 1.0, 1.0, 0.95)))
        self.assertFalse(passes((-0.011, 1.0, 1.0, 1.0), (0.0, 1.0, 1.0, 0.94)))
        winners = {f"{p}.{b}": "R0" for p, b in CELLS}
        winners["Global"] = "U4"
        summary = {
            "screen.tsv": "trial flag\nLocal 0\nGlobal 1\n",
            "transfer.tsv": "Global\tQ0\t" + "a" * 64,
        }
        _, active, tail = extension(winners, summary)
        self.assertEqual(active, {"Transfer", "Global"})
        self.assertEqual(tail[0, 32], ["Q0", "T16", "U4"])
        summary["transfer.tsv"] = "Global\tU5\t" + "a" * 64
        with self.assertRaises(ValueError):
            extension(winners, summary)

    def test_bad_claim_or_bad_work(self):
        row = "D 1 32 T16 0 3 32 0 32 228 77 256 10002"

        def read(s):
            return decision(s, (1, 32, "T16"), {0: -1, 1: 1})

        self.assertEqual(read(row).value, -1)
        for invalid in (" 3 32 1 32 ", " 3 32 0 34 ", " 4 32 0 32 "):
            with self.assertRaises(ValueError):
                read(row.replace(" 3 32 0 32 ", invalid))
        with TemporaryDirectory() as root, self.assertRaises(FileNotFoundError):
            panel(Path(root), "blind-a", "fixture")


if __name__ == "__main__":
    unittest.main()
