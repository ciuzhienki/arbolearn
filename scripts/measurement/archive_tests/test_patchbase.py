"""Check the public-history fallback without archived Git objects or attachments."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .. import patchbase
from ..shared import archive

BASE = "f" * 40


class PatchBase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name) / "study"
        self.entry = {
            "source": "crates/device/src/lib.rs",
            "edits": [[0, 0, "first\n"], [1, 2, ""], [3, 4, "last"]],
            "sha256": hashlib.sha256(b"first\na\r\nc\nlast").hexdigest(),
        }

    def rebuild(self, name="device/src/lib.rs", *, corrupt=False):
        plan = {
            "base": BASE,
            "reference": patchbase.REFERENCE,
            "files": {name: self.entry},
        }
        data = json.dumps(plan).encode()
        recipes = {BASE: hashlib.sha256(data).hexdigest()}
        sources = {Path(self.entry["source"]): b"a\r\nb\nc\nd"}
        with (
            patch.dict(patchbase.RECIPES, recipes),
            patch.object(patchbase, "originals", return_value=sources),
        ):
            patchbase.reconstruct(data + (b" " if corrupt else b""), BASE, self.target)

    def test_uses_original_offsets_and_paths_in_a_new_directory(self):
        self.rebuild()
        path = self.target / "device/src/lib.rs"
        self.assertEqual(path.read_bytes(), b"first\na\r\nc\nlast")
        with self.assertRaises(FileExistsError):
            self.rebuild()
        self.assertEqual(path.read_bytes(), b"first\na\r\nc\nlast")

    def test_rejects_changed_recipe_or_output_before_writing(self):
        with self.assertRaisesRegex(ValueError, "wrong patch recipe"):
            self.rebuild(corrupt=True)
        self.entry["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "wrong reconstructed"):
            self.rebuild()
        self.assertFalse(self.target.exists())

    def test_rejects_escaped_names_and_overlapping_ranges(self):
        with self.assertRaisesRegex(ValueError, "invalid repository path"):
            self.rebuild("../escape")
        self.entry["edits"] = [[0, 3, ""], [2, 4, ""]]
        with self.assertRaisesRegex(ValueError, "bad edit"):
            self.rebuild()
        self.assertFalse(self.target.exists())

    def test_missing_test_archive_names_the_fetch_command(self):
        with (
            patch(
                "sys.argv",
                ["patchbase", next(iter(patchbase.RECIPES)), str(self.target)],
            ),
            patch.object(archive, "CACHE", self.target.parent / "empty"),
            self.assertRaisesRegex(
                FileNotFoundError, "scripts/data fetch --group test-data"
            ),
        ):
            patchbase.main()
        self.assertFalse(self.target.exists())
