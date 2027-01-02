"""Exercise the disposable review with tiny local packages and a fake reviewer."""

import contextlib
import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .. import transient
from ..catalog import MANIFEST, digest
from ..fixtures import encode


class TransientReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.lab = self.root / "archives/lab"
        self.lab.mkdir(parents=True)
        self.keep = self.lab / "review-package-keep"
        self.keep.write_bytes(b"existing")
        self.package = self.root / "arbolearn-studies.tar.gz"
        self.sidecar = self.root / "arbolearn-studies.tar.gz.sha256"
        self.record = "bench/compare/data/sample.csv"
        inventory = "bench/measurements/study.sha256"
        protocol = "docs/performance/demo.md"
        group = {
            "id": "demo",
            "version": "1",
            "topic": "search/demo",
            "bytes": 1,
            "sha256": "0" * 64,
            "source": {
                "inventory": inventory,
                "sha256": hashlib.sha256(b"src").hexdigest(),
            },
            "protocols": [protocol],
            "environment": "CPU",
            "reproduce": ["demo"],
            "files": [
                {
                    "path": self.record,
                    "bytes": 1,
                    "sha256": hashlib.sha256(b"1").hexdigest(),
                }
            ],
        }
        self.files = {
            ".clippy.toml": b"",
            "scripts/test/review": b"#!/bin/sh\nexit 1\n",
            "scripts/test/parallel": b"#!/bin/sh\nexit 1\n",
            "docs/performance/" + "deep/" * 20 + "long.md": b"long path",
            "docs/performance/demo.sh": b"",
            protocol: b"# Demo",
            inventory: b"src",
            str(MANIFEST): encode([group]),
            self.record: b"1",
        }
        reviewer = patch.object(transient.subprocess, "run")
        self.run_script = reviewer.start()
        self.addCleanup(reviewer.stop)

    def build(self, extra=None):
        listing = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in self.files.items()
        )
        with tarfile.open(self.package, "w:gz") as archive:
            for name, data in {**self.files, "FILES.sha256": listing.encode()}.items():
                entry = tarfile.TarInfo(f"arbolearn-studies/{name}")
                entry.size = len(data)
                if name in {
                    "scripts/test/review",
                    "scripts/test/parallel",
                } or name.endswith(".sh"):
                    entry.mode = 0o755
                archive.addfile(entry, io.BytesIO(data))
            if extra:
                archive.addfile(extra)
        self.sign()

    def sign(self):
        self.sidecar.write_text(f"{digest(self.package)}  {self.package.name}\n")

    def review(self, *, verify_only=False):
        original = (self.package.read_bytes(), self.sidecar.read_bytes())
        try:
            with contextlib.redirect_stdout(io.StringIO()) as result:
                transient.review_package(
                    self.root, self.package, verify_only=verify_only
                )
            return result.getvalue()
        finally:
            self.assertEqual(
                original, (self.package.read_bytes(), self.sidecar.read_bytes())
            )
            self.assertEqual(list(self.lab.iterdir()), [self.keep])
            self.assertEqual(self.keep.read_bytes(), b"existing")

    def test_embedded_inventory_only_never_executes(self):
        self.build()
        self.assertIn("without running", self.review(verify_only=True))
        self.run_script.assert_not_called()

    def test_only_the_package_reviewer_runs_with_private_output(self):
        def check(command, *, cwd, env, check):
            self.assertTrue(check)
            self.assertEqual(command, ["scripts/test/review", "--full"])
            self.assertEqual(cwd.parent.parent, self.lab)
            self.assertEqual(env["ARBOLEARN_REVIEW_TREE"], str(cwd))
            self.assertEqual(env["CARGO_NET_OFFLINE"], "true")
            self.assertEqual(Path(env["TMPDIR"]), cwd.parent)
            self.assertEqual(env["ARBOLEARN_REVIEW_JOBS"], "2")
            self.assertEqual(
                (cwd / "scripts/test/review").stat().st_mode & 0o777, 0o755
            )
            self.assertEqual(
                (cwd / "scripts/test/parallel").stat().st_mode & 0o777, 0o755
            )
            target = Path(env["CARGO_TARGET_DIR"])
            self.assertEqual(target.parent, cwd.parent)
            target.mkdir(exist_ok=True)
            (target / "output").write_bytes(b"built")

        self.build()
        self.run_script.side_effect = check
        with patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.root)}, clear=True):
            self.review()
        self.run_script.assert_called_once()

    def test_clean_up_failed_review_and_reject_changes_after_success(self):
        self.build()
        self.run_script.side_effect = subprocess.CalledProcessError(1, "review")
        with self.assertRaises(subprocess.CalledProcessError):
            self.review()

        def change(*args, cwd, **kwargs):
            (cwd / self.record).write_bytes(b"2")

        self.run_script.side_effect = change
        with self.assertRaises(ValueError):
            self.review()

        def reorder(*args, cwd, **kwargs):
            listing = cwd / "FILES.sha256"
            listing.write_bytes(
                b"".join(reversed(listing.read_bytes().splitlines(True)))
            )

        self.run_script.side_effect = reorder
        with self.assertRaisesRegex(ValueError, "review changed"):
            self.review()

    def test_embedded_digests_bind_records_and_source_even_if_inventory_matches(self):
        for path, message in (
            (self.record, "SHA-256 mismatch"),
            ("bench/measurements/study.sha256", "source inventory changed"),
        ):
            with self.subTest(path=path), patch.dict(self.files, {path: b"2"}):
                self.build()
                with self.assertRaisesRegex(ValueError, message):
                    self.review()
        self.run_script.assert_not_called()

    def test_exact_sidecar_required_before_extracting(self):
        self.build()
        for text in (
            "0" * 64 + "  " + self.package.name + "\n",
            self.sidecar.read_text() + "\n",
        ):
            self.sidecar.write_text(text)
            with (
                self.assertRaisesRegex(ValueError, "checksum"),
                patch.object(tarfile, "open", side_effect=AssertionError),
            ):
                self.review()
        self.run_script.assert_not_called()

    def test_reject_unsafe_members_and_duplicates(self):
        for name in (
            "../outside",
            "/outside",
            "bench//compare/test",
            "bench/compare/../test",
            "scripts/test/unknown",
            "bench/compare/target/x",
            ".git/config",
        ):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    ValueError,
                    "invalid repository path|unexpected studies package member",
                ),
            ):
                self.build(tarfile.TarInfo("arbolearn-studies/" + name))
                self.review()
        self.build(tarfile.TarInfo("arbolearn-studies/" + self.record))
        with self.assertRaises(FileExistsError):
            self.review()
        for kind in (
            tarfile.SYMTYPE,
            tarfile.LNKTYPE,
            tarfile.GNUTYPE_SPARSE,
            tarfile.FIFOTYPE,
            tarfile.DIRTYPE,
        ):
            entry = tarfile.TarInfo("arbolearn-studies/bench/compare/extra")
            entry.type = kind
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(ValueError, "unexpected studies package member"),
            ):
                self.build(entry)
                self.review()
        self.run_script.assert_not_called()

    def test_reject_wrong_mode_prefix_and_truncated_gzip(self):
        for name in ("other/src/lib.rs", "arbolearn-studies/src/lib.rs"):
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if name.startswith("arbolearn") else 0o644
            self.build(entry)
            with self.assertRaisesRegex(ValueError, "unexpected .*package"):
                self.review()
        self.build()
        self.package.write_bytes(self.package.read_bytes()[:-4])
        self.sign()
        with self.assertRaises((ValueError, EOFError, OSError)):
            self.review()
        self.run_script.assert_not_called()

    def test_refuse_linked_scratch_before_creating_lab(self):
        self.build()
        other = self.root / "other"
        (self.root / "archives").rename(other)
        (self.root / "archives").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            transient.review_package(self.root, self.package, verify_only=True)
        self.assertFalse((self.root / "lab").exists())
