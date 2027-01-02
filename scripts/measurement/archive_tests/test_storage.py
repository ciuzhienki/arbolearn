"""Check the provenance rules that Arbolearn adds to the shared catalog."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from ..catalog import (
    check_references,
    datasets,
    locate,
    parse,
    relative,
    section_titles,
    select,
)
from ..fixtures import encode, pack, use_cache
from ..storage import inspect


def project(member):
    return {"records": {member["path"]: {"collection": member["collection"]}}}


class Provenance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        use_cache(self, self.root / "cache")
        self.member = "bench/small/cases.csv"
        folder = self.root / "bench/small"
        folder.mkdir(parents=True)
        (folder / "cases.csv").write_bytes(b"seed,total\n19,2\n")
        (folder / "second.csv").write_bytes(b"seed,total\n20,3\n")
        (folder / "protocol.md").write_text("# A Test Study\n")
        (folder / "study.sha256").write_text("source digest\n")
        item = {
            "id": "alpha",
            "version": "1.2",
            "source": {"inventory": "bench/small/study.sha256"},
            "environment": "CPU",
            "protocols": ["bench/small/protocol.md"],
            "reproduce": ["python3 study.py"],
            "files": ["bench/small/second.csv", self.member],
        }
        self.data, self.group = pack(self.root, self.root, item)

    def encoded(self, **change):
        (group,) = json.loads(self.data)["groups"]
        if "project" in change:
            change["project"] = {**group["project"], **change["project"]}
        return encode([{**group, **change}])

    def test_protocol_names_undo_the_move(self):
        moved = ["crates/bench/study.md", "docs/study.md"]
        for inventory, names in (
            ("bench/study.sha256", ["bench/study.md", "docs/study.md"]),
            ("crates/bench/study.sha256", moved),
        ):
            source = {"inventory": inventory, "sha256": "0" * 64}
            data = self.encoded(protocols=moved, source=source, project={"frozen": {}})
            self.assertEqual(datasets(data)["alpha"]["protocols"], names)

    def test_references_skip_headings_inside_fenced_code(self):
        text = b"# Title\n````sh\n```\n# Comment\n````\n~~~\n## Skip\n~~~\n## Part"
        self.assertEqual(section_titles(text), {"Title", "Part"})

    def test_archive_writer_must_read_every_byte_and_match_each_digest(self):
        def partial(item, stream):
            stream.read(item["bytes"] - 1)

        with self.assertRaisesRegex(ValueError, "incomplete"):
            inspect(self.group, consume=partial)
        with self.assertRaisesRegex(ValueError, "one record destination"):
            inspect(self.group, self.root, consume=partial)
        self.group["files"][-1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect(self.group, consume=lambda item, f: f.read(item["bytes"]))

    def test_review_dependencies_are_explicit_and_traversed_once(self):
        models = {"id": "models", "requires": ["replay"]}
        choices = {"id": "choice", "requires": ["models", "replay"]}
        groups = {"choice": choices, "replay": self.group, "models": models}
        self.assertEqual(select(groups, ["choice"]), [choices])
        self.assertEqual(
            select(groups, ["choice", "choice"], review=True),
            [choices, self.group, models],
        )
        del groups["replay"]
        with self.assertRaisesRegex(ValueError, "unknown dataset replay"):
            select(groups, [], review=True)

    def test_lookup_resolves_shared_and_indirect_inputs_once(self):
        models = {"id": "models", "files": [], "requires": ["replay"]}
        draws = {"id": "replay", "files": [], "requires": ["models"]}
        group = self.group | {"requires": ["models"]}
        entry = locate([models, draws, group], self.member)
        self.assertEqual(entry["review_requires"], ["models"])
        self.assertEqual(entry["review_datasets"], ["models", "replay", "alpha"])

    def test_collection_lookup_is_offline_and_checks_the_record_reference(self):
        group = copy.deepcopy(self.group)
        ref = {"protocol": "bench/small/protocol.md", "section": "A Test Study"}
        member = next(m for m in group["files"] if m["path"] == self.member)
        self.assertEqual(locate([group], self.member)["collection"]["status"], "group")
        with self.assertRaisesRegex(ValueError, "unknown measurement"):
            locate([group], "missing.csv")
        for status in ("steps", "incomplete"):
            member["collection"] = dict(ref, status=status)
            results = locate(
                datasets(self.encoded(project=project(member))).values(), self.member
            )
            self.assertEqual(results["collection"]["commands"], [])
            self.assertEqual(results["collection"]["status"], status)
        member["collection"] = dict(ref, command_index=0)
        self.assertEqual(
            locate([group], self.member)["collection"]["commands"], group["reproduce"]
        )
        check_references([group], lambda path: (self.root / path).read_bytes())
        member["collection"]["section"] = "A Missing Heading"
        with self.assertRaisesRegex(ValueError, "missing section"):
            check_references([group], lambda path: (self.root / path).read_bytes())
        for bad in (
            dict(ref, command_index=True),
            dict(ref, command_index=0, extra=True),
            dict(ref, command_index=-1),
            dict(ref, command_index=1),
            dict(ref, command_index=0, status="steps"),
            dict(ref, status="unsure"),
            dict(ref, status="steps", protocol="elsewhere.md"),
            {"protocol": ref["protocol"], "status": "incomplete"},
        ):
            member["collection"] = bad
            with self.assertRaisesRegex(ValueError, "invalid collection reference"):
                datasets(self.encoded(project=project(member)))

    def test_manifest_validation_and_source_evidence(self):
        mapping = datasets(self.data)
        self.assertEqual(select(mapping, []), [self.group])
        with self.assertRaisesRegex(ValueError, "unknown"):
            select(mapping, ["typo"])
        check_references([self.group], lambda path: (self.root / path).read_bytes())
        with self.assertRaisesRegex(ValueError, "inventory"):
            check_references(
                [self.group],
                lambda path: (
                    b"changed"
                    if path.suffix == ".sha256"
                    else (self.root / path).read_bytes()
                ),
            )
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            check_references([self.group], lambda _: b"changed")
        with self.assertRaisesRegex(ValueError, "repeats a key"):
            parse('{"schema": 1, "schema": 1}')
        for name in (
            "",
            ".",
            "../escape",
            "docs/a/../b",
            "docs/a//b",
            "bench\\x",
            "/docs/a",
            ".git/HEAD",
        ):
            with self.assertRaises(ValueError):
                relative(name)
        for change, message in (
            ({"source": "commit 1"}, "source fingerprint"),
            ({"source": {**self.group["source"], "commit": "uncommitted"}}, "commit"),
            ({"project": {"other": {}}}, "unknown project field"),
            ({"project": {"frozen": {"other.md": "0" * 64}}}, "protocol fingerprint"),
            ({"project": {"records": {"other.csv": {}}}}, "unknown record"),
            ({"project": {"frozen": {}}}, "does not freeze"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                datasets(self.encoded(**change))


if __name__ == "__main__":
    unittest.main()
