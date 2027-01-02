"""Offline checks for the stopped run and the arithmetic diagnosis."""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

import failure
import model
from test_review import fake


class Diagnosis(unittest.TestCase):
    def test_singleton_after_first_restart(self):
        digest, rows = failure.cuts()
        self.assertEqual(
            digest, "aef62262bd7e1175f08878f03bd1483485f368869ccd4ad5375edc99cc47065c"
        )
        self.assertEqual([r["full_rows"] for r in rows], [10, 13, 9])
        self.assertEqual([r["restored_rows"] for r in rows], [1, 12, 9])
        self.assertEqual(rows[0]["restored_stock"], "0")
        self.assertEqual(rows[0]["remaining"], 1)
        self.assertEqual(failure.arithmetic(), ("26800000", "00000000"))

    def test_partial_trial(self):
        rows = fake(failure.SEED, failure.TRIAL)
        failure.first_row(rows[:1], model.SPANS)
        with self.assertRaisesRegex(ValueError, "failure location"):
            failure.first_row(rows, model.SPANS)
        rows[0]["timings"][0]["work"]["lookups"] += 1
        with self.assertRaisesRegex(ValueError, "projection work"):
            failure.first_row(rows[:1], model.SPANS)

    def test_mismatch_is_required(self):
        actual = {
            "seed": failure.SEED,
            "workload": "mix",
            "arm": "resume",
            "losses": ["1" * 64, "2" * 64],
            "state": ["3" * 64, "4" * 64],
            "greedy": [[[0] * 13, [0] * 13]] * 2,
        }
        reference = {
            "losses": "1" * 64,
            "state": "3" * 64,
            "greedy": [0] * 13,
            "greedy_target": [0] * 13,
        }
        failure.mismatch(actual, reference)
        actual["state"][1] = actual["state"][0]
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            failure.mismatch(actual, reference)

    def test_missing_and_malformed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                failure.run(root)
            packet = root / failure.PARTIAL
            with tarfile.open(packet, "w:xz") as dest:
                pass
            with self.assertRaisesRegex(ValueError, "incomplete partial"):
                failure.archive(packet)
            with tarfile.open(packet, "w:xz") as dest:
                item = tarfile.TarInfo("before.json")
                item.size = 3
                for _ in range(2):
                    dest.addfile(item, io.BytesIO(b"{}\n"))
            with self.assertRaisesRegex(ValueError, "unexpected partial"):
                failure.archive(packet)


if __name__ == "__main__":
    unittest.main()
