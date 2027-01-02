"""Compare wide certificates with the original streams, including wasted work."""

import copy
import json
import unittest

import batch
import traces


class Wide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = traces.ARCHIVE / "screen"
        with (base / "batch.jsonl").open() as fp:
            cls.samples = [
                (x, r)
                for x, (r, _) in zip(
                    map(json.loads, fp),
                    traces.records(base / "evidence.jsonl"),
                    strict=True,
                )
            ]

    def test_preserve_archive(self):
        self.assertEqual(len(self.samples), 51)
        for x, r in self.samples:
            actual = batch.restore(x, r)
            row = batch.inspect(actual, r)
            self.assertEqual(row["pick"], r["widths"][0]["pick"])
            self.assertEqual(
                row["used"], row["direct"] + row["completed"] + row["unfinished"]
            )

    def test_count_incomplete_episodes(self):
        x, r = next(
            (x, r)
            for x, r in self.samples
            if x["seed"] == 9452831 and x["task"] == "cartpole"
        )
        row = batch.inspect(batch.restore(x, r), r)
        self.assertEqual((row["finished"], row["ticks"]), (9, 81))
        self.assertEqual(row["unfinished"], 23 * 81)
        self.assertEqual((row["saved"], row["saved_model"]), (1037, 2074))

    def test_no_unstarted_suffix_at_full_width(self):
        for x, r in self.samples:
            if x["task"] == "dispatch":
                row = batch.inspect(batch.restore(x, r), r)
                self.assertEqual(row["finished"], 32)
                self.assertEqual((row["saved"], row["saved_model"]), (0, 0))

    def test_reject_changed_event_cost(self):
        x, r = self.samples[0]
        other = copy.deepcopy(x)
        other["terms"][0][1] += 1
        with self.assertRaises(AssertionError):
            batch.restore(other, r)

    def test_reject_silent_action_change(self):
        x, r = self.samples[0]
        changed = copy.deepcopy(batch.restore(x, r))
        changed["prefix"]["actions"][0] = ""
        with self.assertRaises(AssertionError):
            batch.inspect(changed, r)


if __name__ == "__main__":
    unittest.main()
