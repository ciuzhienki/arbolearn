"""Check projected decision records without any archive."""
# usage: python3 -BS test_rows.py

import gzip
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import rows


def decision(study, slot=None, value=b"new"):
    tag, width, _ = rows.CHOICES[study]
    row = [tag] + [str(i).encode() for i in range(1, width)]
    if slot is not None:
        row[slot] = value
    return b"\t".join(row) + b"\n"


class Cases(unittest.TestCase):
    def test_times_are_separate_from_scores_and_moves(self):
        for study, (_, _, move) in rows.CHOICES.items():
            with self.subTest(study=study):
                row = rows.stable(study, decision(study))
                self.assertEqual(row, rows.stable(study, decision(study, -1)))
                score = rows.stable(
                    study, decision(study, move - 1 if move == 14 else move + 1)
                )
                self.assertNotEqual(row[0], score[0])
                self.assertEqual(row[1:], score[1:])
                change = rows.stable(study, decision(study, move))
                self.assertEqual(row[1], change[1])
                self.assertNotEqual(row[2], change[2])
                with self.assertRaises(ValueError):
                    rows.stable(study, decision(study)[:-1])

    def test_panel_order_and_coverage(self):
        d = decision("defaults")
        board = b"W\t1\t2\t3\t4\t5\t6\t7\n"
        with tempfile.TemporaryDirectory() as path, redirect_stdout(io.StringIO()):
            root = Path(path)
            observed = root / "trial"
            observed.mkdir()
            (root / "one.tsv.gz").write_bytes(gzip.compress(board + d))
            file = observed / "one.tsv.gz"
            for bad in (
                board,
                board + d + d,
                board + decision("defaults", 3),
                board.replace(b"1", b"0") + d,
            ):
                file.write_bytes(gzip.compress(bad))
                with self.assertRaises(ValueError):
                    rows.compare("defaults", root, observed)
            file.write_bytes(gzip.compress(board + decision("defaults", 4)))
            self.assertEqual(
                rows.compare("defaults", root, observed),
                {"decisions": 1, "changed": 1, "choices": 1},
            )
            (observed / "extra.tsv.gz").write_bytes(file.read_bytes())
            with self.assertRaises(ValueError):
                rows.compare("defaults", root, observed)


if __name__ == "__main__":
    unittest.main()
