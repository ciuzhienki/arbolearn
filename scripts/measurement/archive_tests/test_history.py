"""Export moved files with no old commits and reject ambiguous inputs."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .. import history, patchbase, relocation
from ..catalog import current


class HistoricalSource(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.path = Path("bench/before.rs")
        self.local = self.root / current(self.path)
        self.local.parent.mkdir(parents=True)
        self.source = b"line one\r\nlast"
        self.original = "première\nline one\r\n".encode()
        self.local.write_bytes(self.source)
        self.plan = {
            self.path: {
                "input": history.sha(self.source),
                "edits": history.difference(self.source, self.original),
                "sha256": history.sha(self.original),
            }
        }

    def test_recover_only_named_blobs(self):
        self.plan[Path("src/added.rs")] = None
        self.plan[Path("bench/archived.csv")] = {
            "input": None,
            "edits": [[0, 0, "source"]],
            "sha256": history.sha(b"source"),
        }
        with patch.object(history, "recipe", return_value=self.plan):
            files = history.originals(self.root, history.REFERENCE, self.plan)
        self.assertEqual(
            files, {self.path: self.original, Path("bench/archived.csv"): b"source"}
        )
        with self.assertRaisesRegex(ValueError, "unknown historical"):
            history.recover(self.root, self.plan, [Path("src/other.rs")])

    def test_changed_inputs_and_outputs_fail_before_export(self):
        output = self.root / "destination"
        self.plan[self.path]["patch"] = True
        with (
            patch.object(patchbase, "ROOT", self.root),
            patch.object(history, "recipe", return_value=self.plan),
            patch("sys.argv", ["base", history.REFERENCE, str(output)]),
        ):
            self.local.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "changed source"):
                patchbase.main()
            self.local.write_bytes(self.source)
            self.plan[self.path]["edits"] = []
            with self.assertRaisesRegex(ValueError, "wrong reconstructed"):
                patchbase.main()
            self.assertFalse(output.exists())

    def test_patch_export_survives_later_edits_to_current_sources(self):
        output = self.root / "destination"
        path = Path("src/old.rs")
        (self.root / "src").mkdir()
        (self.root / path).write_bytes(b"later patch target")
        self.local.write_bytes(b"unrelated edit")
        self.plan[path] = {
            "patch": True,
            "input": None,
            "edits": [[0, 0, "original"]],
            "sha256": history.sha(b"original"),
        }
        with (
            patch.object(patchbase, "ROOT", self.root),
            patch.object(history, "recipe", return_value=self.plan),
            patch("sys.argv", ["base", history.REFERENCE, str(output)]),
        ):
            patchbase.main()
        self.assertEqual((output / path).read_bytes(), b"original")
        self.assertFalse((output / self.path).exists())
        self.assertEqual((self.root / path).read_bytes(), b"later patch target")

    @unittest.skipUnless(relocation.LAYOUT.parts[0] == "crates", "already restored")
    def test_without_old_commit_verifies_layout_before_rewriting(self):
        target = self.root / "export"
        copy = target / current(self.path)
        copy.parent.mkdir(parents=True)
        copy.write_bytes(self.source)
        layout = target / relocation.LAYOUT
        layout.parent.mkdir(parents=True)
        content = self.plan[self.path]
        layout.write_text(f"{content['sha256']} {content['input']}  {self.path}\n")
        with patch.object(history, "recipe", return_value=self.plan):
            self.local.write_bytes(b"wrong source")
            with self.assertRaisesRegex(ValueError, "changed source"):
                relocation.restore_sources(self.root, target)
            self.assertEqual(copy.read_bytes(), self.source)
            self.local.write_bytes(self.source)
            relocation.restore_sources(self.root, target)
        self.assertEqual((target / self.path).read_bytes(), self.original)
        self.assertEqual(self.local.read_bytes(), self.source)

    def test_history_does_not_accept_a_foreign_revision(self):
        with self.assertRaisesRegex(ValueError, "need historical"):
            history.originals(self.root, "0" * 40, self.plan)

    def test_patch_edits_keep_missing_final_newline(self):
        for source in (b"", b"x\r\n", b"a\naa", b"one\ntwo\nthree"):
            for target in (b"", b"x\n", b"x\r\nmore", b"one\nnew\nthree"):
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        history.replace(
                            source,
                            history.difference(source, target),
                            hashlib.sha256(target).hexdigest(),
                            self.path,
                        ),
                        target,
                    )


if __name__ == "__main__":
    unittest.main()
