"""Offline coverage of the singleton guard without timing records."""

import tempfile
import unittest
from pathlib import Path

import model
import review


class Guard(unittest.TestCase):
    def test_uniform_single_feature(self):
        rows = [(4, {0}, 20)] * model.STEPS
        baseline = model.ledger(rows, "cursor", ())
        for arm, total in (
            ("short", 48),
            ("medium", 24),
            ("full", 12),
            ("pair", 12),
            ("resume", 15),
        ):
            result = model.ledger(rows, arm, ())
            self.assertEqual(result["discarded_tables"], total)
            self.assertEqual(result["fallback_updates"], 384)
            self.assertEqual(result["payload"], 0)
            self.assertGreaterEqual(result["lookups"], 384 * 8)
            for key in ("hidden", "heads", "refreshes", "indexed", "tables"):
                self.assertEqual(result[key], baseline[key])

    def test_last_update_after_a_cut(self):
        rows = [(4, {0, 1}, 20)] * model.STEPS
        rows[31] = (4, {0}, 20)
        full = model.ledger(rows, "pair", ())
        resumed = model.ledger(rows, "resume", ())
        self.assertEqual(full["discarded_tables"], 0)
        self.assertEqual(resumed["discarded_tables"], 1)
        self.assertEqual(resumed["discarded_bytes"], 756)
        self.assertEqual(resumed["fallback_updates"], 1)
        self.assertEqual(resumed["indexed"], 383)
        old = model.prior.ledger(rows, "resume", ())
        self.assertEqual(resumed["lookups"], old["lookups"])
        self.assertEqual(resumed["hidden"] - old["hidden"], 12 - 2)
        self.assertEqual(resumed["heads"] - old["heads"], 44 - 10)
        self.assertEqual(resumed["refreshes"], old["refreshes"] - 1)

    def test_no_change_without_single_rows(self):
        rows = [(6, {0, 1, 2, 3, 4}, 29)] * model.STEPS
        for arm in (*model.ARMS, "resume"):
            old = model.prior.ledger(rows, arm, model.SPANS)
            new = model.ledger(rows, arm, model.SPANS)
            self.assertEqual(new.pop("discarded_tables"), 0)
            self.assertEqual(new.pop("discarded_bytes"), 0)
            self.assertEqual(new.pop("fallback_updates"), 0)
            self.assertEqual(old, new)

    def test_data_and_seed_checks(self):
        self.assertEqual(len(review.inputs()[1]), 96)
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            review.run(Path(folder))


if __name__ == "__main__":
    unittest.main()
