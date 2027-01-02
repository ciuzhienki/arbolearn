"""Check split and historical source exports without fetching any data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .. import checkout, library
from ..catalog import MOVED, current, digest
from ..relocation import LAYOUT, revisions


class BeforeCrates(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.raw = {"src/lib.rs": "old", "python/model.py": "reference"}
        self.files = {
            Path("src/lib.rs"): "new",
            Path("src/new.rs"): "split",
            Path("crates/sampling/src/lib.rs"): "moved",
            Path("research/jax/model.py"): "new reference",
            Path("examples/example.rs"): "shared",
            library.LISTING: self.entry("python/model.py"),
            library.SOLVER: self.entry("src/lib.rs"),
        }
        for name, data in self.files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(data)

    def entry(self, name):
        checksum = hashlib.sha256(self.raw[name].encode()).hexdigest()
        return f"{checksum}  {name}\n"

    def test_export_uses_only_the_recorded_library(self):
        with patch.object(checkout, "source_files", return_value=self.files):
            fresh = self.root / "current"
            checkout.copy_sources(self.root, fresh, [], measured=False)
            for name, data in self.files.items():
                self.assertEqual((fresh / name).read_text(), data)
            with patch.object(library, "record", return_value=self.raw):
                keep, files = library.prepare(self.root, set(self.files))
        self.assertEqual(keep, {library.SOLVER, Path("examples/example.rs")})
        prior = self.root / "prior"
        library.write(self.root, prior, files, keep_tests=False)
        self.assertEqual((prior / "src/lib.rs").read_text(), "old")
        self.assertEqual((prior / "python/model.py").read_text(), "reference")
        self.assertEqual((self.root / "src/lib.rs").read_text(), "new")
        with self.assertRaises(FileExistsError):
            library.write(self.root, prior, files, keep_tests=False)
        with self.assertRaisesRegex(ValueError, "disposable"):
            library.write(self.root, self.root, files, keep_tests=False)

    def test_missing_surplus_and_corrupted_files_are_rejected(self):
        for raw in [
            {},
            {**self.raw, "extra.rs": ""},
            {**self.raw, "src/lib.rs": "wrong"},
            {**self.raw, "../other": ""},
        ]:
            with (
                self.subTest(names=list(raw)),
                patch.object(library, "record", return_value=raw),
                self.assertRaises(ValueError),
            ):
                library.prepare(self.root, set(self.files))

    def test_builder_verifies_inputs_before_writing(self):
        dest = self.root / "package"
        for name, data in self.raw.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
        library.build(self.root, self.root, dest)
        self.assertEqual(json.loads((dest / library.MEMBER).read_text()), self.raw)
        (self.root / "src/lib.rs").write_text("incorrect")
        with self.assertRaisesRegex(ValueError, "wrong pre-split"):
            library.build(self.root, self.root, dest)

    def test_pre_move_recipe_has_every_required_input(self):
        root = Path(__file__).resolve().parents[3]
        if not MOVED or not (root / LAYOUT).is_file():
            return

        def read(path):
            return (root / path).read_bytes()

        prior = library.inputs(read) if (root / library.LISTING).is_file() else {}
        for name, (_, expected) in revisions(read).items():
            path = current(name)
            with self.subTest(name=name):
                actual = prior[path] if path in prior else digest(root / path)
                self.assertEqual(actual, expected, str(path))
