"""Check score aggregation, tie rules, candidate pools, and model receipts."""
# usage: python3 -BS test_selection.py

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from selection import HERE, METHODS, finalists, locks, rank, seeds, sha, verify_weights


def scores():
    return {f"{b} {m}": [[1.0, 0.003]] for b in (1, 2) for m in METHODS}


class SelectionTests(unittest.TestCase):
    def test_openings(self):
        published = (HERE / "reproduce.md").read_text()
        rounds = [seeds(stage, published) for stage in ("dev", "select", "fit")]
        self.assertEqual(list(map(len, rounds)), [4, 8, 8])
        self.assertEqual(len(set().union(*rounds)), 20)
        with self.assertRaisesRegex(ValueError, "time seed"):
            seeds("fit", '"time": "' + "0" * 64 + '"')

    def test_every_seed_and_position_counts(self):
        records = []
        for rate, losses in [(0.03, [0, 0, 0, 4]), (0.01, [1] * 4), (0.001, [2] * 4)]:
            for i, loss in enumerate(losses):
                seed, position = divmod(i, 2)
                job = len(records) // 2, "Mean", 2, rate, seed
                records.append((job, position, (loss,)))
        table = scores() | rank(records, 4)
        table["1 Prior"] = [[1, 1.0]]
        self.assertEqual(table["2 Mean"], [[1, 0.01], [1, 0.03], [2, 0.001]])
        self.assertEqual(finalists(table, 2)["2"]["Mean"], [0.01, 0.03])
        self.assertEqual(finalists(table, 1)["2"]["Mean"], [0.01])
        self.assertEqual(finalists(table, 2)["1"]["Prior"], [1.0])
        with self.assertRaisesRegex(ValueError, "evaluation count"):
            rank(records[:-1], 4)

    def test_comparators_and_ties(self):
        table = scores()
        for name in (
            "Dense",
            "Dense4",
            "DenseRidge",
            "Stratified",
            "Context4",
            "Mean",
            "Ordered",
        ):
            table[f"1 {name}"] = [[0, 0.001]]
        table["1 Mean3"] = [[0.01, 0.001]]
        table["1 Plain4"] = [[0.3, 0.003]]
        table["1 Ridge"] = [[0.2, 0.01]]
        table["1 Hajek4"] = table["1 Log4"] = [[1, 0.001]]
        self.assertEqual(locks(table, 1), ["Mean3", "Plain4", "Ridge", "Hajek4"])
        table["2 Power"] = [[0.2, 1.02]]
        self.assertEqual(locks(table, 2), ["Cross3", "Power", "Power", "Direct4"])

    def test_changed_model(self):
        with TemporaryDirectory() as folder:
            fit = Path(folder)
            (fit / "models").mkdir()
            path = fit / "models/0.bin"
            path.write_bytes(b"original")
            (fit / "weights.sha256").write_text(f"{sha(path)}  models/0.bin\n")
            verify_weights(fit, 1)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed fit/models/0"):
                verify_weights(fit, 1)


if __name__ == "__main__":
    unittest.main()
