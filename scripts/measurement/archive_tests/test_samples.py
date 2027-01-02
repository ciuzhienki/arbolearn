"""Exercise migration boundaries without a cache, release, or historical data."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from ..catalog import MANIFEST, check_references
from ..fixtures import pack, use_cache
from ..policy import metadata_only
from ..privacy import MEMBERS, redact
from ..relocation import LAYOUT, measured, revisions
from ..samples import LISTING, check_public, read_group
from ..storage import inspect


class TestData(unittest.TestCase):
    def test_migration_reviewers_match_the_selected_tree(self):
        inventory = Path("crates/bench/measurements/live.sha256")
        reader = Path("crates/bench/compare/review.py")
        script = b"print(1)\n"
        listing = f"{hashlib.sha256(script).hexdigest()}  {reader}\n".encode()
        group = {
            "id": "live",
            "source": {
                "inventory": str(inventory),
                "sha256": hashlib.sha256(listing).hexdigest(),
                "basis": "migration",
            },
            "protocols": [],
            "files": [],
        }
        files = {inventory: listing, reader: script}
        check_references([group], files.__getitem__, moved=True)
        files[reader] = b"print(2)\n"
        with self.assertRaisesRegex(ValueError, "digest changed for .*review.py"):
            check_references([group], files.__getitem__, moved=True)
        check_references(
            [group], {inventory.relative_to("crates"): listing}.__getitem__, moved=False
        )

    def test_current_catalog_reads_the_same_inputs_in_a_restored_tree(self):
        inventory = "crates/bench/measurements/samples.sha256"
        protocol = "crates/bench/measurements/samples.md"
        data = b"verified inputs\n"
        group = {
            "id": "test-data",
            "source": {
                "inventory": inventory,
                "sha256": hashlib.sha256(data).hexdigest(),
            },
            "protocols": [protocol],
            "files": [],
        }
        for moved in (True, False):
            with self.subTest(moved=moved):
                files = {Path(inventory): data, Path(protocol): b"Instructions\n"}
                if not moved:
                    files = {path.relative_to("crates"): v for path, v in files.items()}
                check_references([group], files.__getitem__, moved=moved)
                with self.assertRaisesRegex(ValueError, "inventory changed"):
                    check_references([group], lambda _: b"changed", moved=moved)
        self.assertEqual(group["source"]["inventory"], inventory)
        self.assertEqual(group["protocols"], [protocol])

    def test_sample_list_binds_every_member(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            use_cache(self, root / "cache")
            inventory = LISTING
            source = "bench/fixture.csv"
            body = b"1,2\n"
            (root / source).parent.mkdir(parents=True)
            (root / source).write_bytes(body)
            (root / inventory).parent.mkdir(parents=True, exist_ok=True)
            (root / inventory).write_text(
                f"{hashlib.sha256(body).hexdigest()}  {source}\n"
            )
            protocol = "read.md"
            (root / protocol).write_text("Synthetic test\n")
            plan = {
                "id": "test-data",
                "version": "1",
                "source": {"inventory": str(inventory), "basis": "migration"},
                "environment": "synthetic",
                "protocols": [protocol],
                "reproduce": ["true"],
                "files": [source],
            }
            data, packed = pack(root, root, plan)
            (root / MANIFEST).parent.mkdir()
            (root / MANIFEST).write_bytes(data)

            def read(path):
                return (root / path).read_bytes()

            group = read_group(read)
            self.assertEqual(group, packed)
            inspect(group, root / "copy")
            self.assertEqual((root / "copy" / source).read_bytes(), body)
            (root / inventory).write_text("")
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                read_group(read)

    def test_protocol_cannot_hide_a_table(self):
        for name, role in [
            ("results.tsv", "protocol"),
            ("trial.json", "manifest"),
            ("case.txt", "fixture"),
        ]:
            with self.assertRaisesRegex(ValueError, "outside Git"):
                metadata_only({Path(name): (role, "A purpose")})

    def test_changed_source_cannot_impersonate_a_frozen_protocol(self):
        name = Path("bench/protocol.md")
        old = hashlib.sha256(b"old").hexdigest()
        new = hashlib.sha256(b"new").hexdigest()
        entry = f"{old} {new}  {name}\n".encode()
        mapping = revisions({LAYOUT: entry}.__getitem__)
        self.assertEqual(measured(name, b"new", mapping), old)
        self.assertNotEqual(measured(name, b"other", mapping), old)
        with self.assertRaisesRegex(ValueError, "invalid moved file"):
            revisions({LAYOUT: entry * 2}.__getitem__)

    def test_public_receipt_spans_both_attachments(self):
        def group(name):
            return {"files": [{"path": "bench/compare/data/" + name, "sha256": name}]}

        samples = group("benchmarks.json")
        study = group("study.json")
        receipt = b'{"public_sha256":{"benchmarks.json":"benchmarks.json","study.json":"study.json"}}'
        check_public(samples, study, receipt)
        with self.assertRaisesRegex(ValueError, "public provenance"):
            check_public(
                samples, study, receipt.replace(b':"benchmarks.json"', b':"prior"')
            )

    def test_unregistered_record_cannot_be_redacted(self):
        for name in MEMBERS:
            with self.assertRaisesRegex(ValueError, "unexpected input"):
                redact(name, b"{}")
