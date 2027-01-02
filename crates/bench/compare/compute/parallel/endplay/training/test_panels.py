"""Exercise split and offline checks with synthetic labels and in-memory files."""

import json
import unittest
from unittest.mock import Mock, patch

import panels
from test_source import MOVES, ROOT, VALUES

source = panels.source
SEED = (1 << 64) - 1
RAW = source.compact([{"moves": MOVES, "values": VALUES}])


class Directory(dict):
    def __truediv__(self, name):
        return Mock(read_bytes=Mock(return_value=self[name]))


class Panels(unittest.TestCase):
    def setUp(self):
        files, self.keys = panels.panel("validation", RAW, 1, SEED, set())
        self.files = Directory(files)

    def test_replay_and_label_separation(self):
        self.assertEqual(self.files["validation.txt"], source.lines([ROOT]))
        self.assertEqual(
            self.files["validation.tsv"],
            b"root\taction\twdl\n"
            + b"".join(f"0\t{a}\t{v}\n".encode() for a, v in VALUES),
        )
        meta = json.loads(self.files["validation.json"])
        self.assertEqual(meta["moves"], [MOVES])
        self.assertNotIn("values", meta)
        with patch.object(panels, "solve") as solve:
            got = panels.audit(self.files, "validation", set(), (1, SEED))
            self.assertEqual(got, (self.keys, SEED))
            solve.assert_not_called()
            solve.return_value = b"[]"
            with self.assertRaisesRegex(ValueError, "solver replay"):
                panels.audit(self.files, "validation", set(), (1, SEED), "compare")
            solve.assert_called_once_with("compare", 1, SEED)

    def test_stage_parameters(self):
        for count, seed in [
            (1, 0),
            (0, 1),
            (1, SEED + 1),
            (True, 1),
            (1, panels.TRAINING_SEED),
        ]:
            with self.assertRaises(ValueError):
                panels.parameters(count, seed)
        for expected in [(2, SEED), (1, 12)]:
            with self.assertRaisesRegex(ValueError, "count or seed"):
                panels.audit(self.files, "validation", set(), expected)
        with self.assertRaisesRegex(ValueError, "blind requires"):
            panels.verify(None, None, blind=(1, SEED))
        with self.assertRaisesRegex(ValueError, "seed reused"):
            panels.verify(None, None, (1, SEED), (2, SEED))

    def test_reject_edited_files(self):
        for name, corrupt in [
            (
                "validation.tsv",
                self.files["validation.tsv"].replace(b"0\t48\t1", b"0\t48\t-1"),
            ),
            (
                "validation.tsv",
                self.files["validation.tsv"].replace(b"0\t48", b"-1\t48"),
            ),
            ("validation.txt", b"0 1 0 1\n"),
            (
                "validation.json",
                self.files["validation.json"].replace(b"validation", b"blind"),
            ),
        ]:
            files = Directory(self.files)
            files[name] = corrupt
            with self.subTest(name=name), self.assertRaises(ValueError):
                panels.audit(files, "validation", set())

    def test_earlier_child_and_validation_block_the_blind_stage(self):
        child = source.children(ROOT)[48]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            panels.audit(self.files, "validation", {source.canonical(*child[:2])})
        same, _ = panels.panel("blind", RAW, 1, 12, set())
        self.files.update(same)
        with patch.object(panels, "development", side_effect=lambda _: ({}, set())):
            with self.assertRaisesRegex(ValueError, "overlapping"):
                panels.verify(None, self.files, (1, SEED), (1, 12))
            with patch.object(panels, "solve") as solve:
                with self.assertRaisesRegex(ValueError, "seed reused"):
                    panels.generate(None, self.files, "blind", 1, SEED, None)
                solve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
