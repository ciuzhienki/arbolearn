"""Exercise data-only thresholds, Git index inspection, and an isolated replay."""

import csv
import hashlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .catalog import INDEX, MANIFEST, RETAINED, digest, render
from .checkout import MEASURED, export_sources, prepared, run, study_sources
from .fixtures import pack, use_cache
from .policy import EXPLAIN, LIMIT, audit, check, git, violations


class DataRules(unittest.TestCase):
    def test_boundaries_apply_only_to_experimental_data(self):
        summary = Path("bench/summary.tsv")
        source = Path("bench/engine.rs")
        for size, purpose, blocked in (
            (EXPLAIN, "Small return table", False),
            (EXPLAIN + 1, "", True),
            (EXPLAIN + 1, "Returns by control", False),
            (LIMIT, "Returns by control", False),
            (LIMIT + 1, "Returns by control", True),
        ):
            with self.subTest(size=size, purpose=purpose):
                files = {source: LIMIT + 1, summary: size}
                self.assertEqual(
                    bool(list(violations(files, {summary: purpose}, set()))), blocked
                )

    def test_unregistered_shards_and_known_originals_cannot_return(self):
        shards = {Path(f"bench/panel-{i}.csv"): 90000 for i in range(12)}
        self.assertEqual(len(list(violations(shards, {}, set()))), 12)
        for name in (
            "bench/run.out",
            "docs/performance/panel",
            "scripts/samples.txt",
            "results/batch.abc",
            "exploration/large.newformat",
        ):
            self.assertTrue(list(violations({Path(name): LIMIT + 1}, {}, set())))
        panels = {key: "Old run" for key in shards}
        self.assertIn("numbered", next(violations(shards, panels, set())))
        self.assertEqual(len(list(violations(shards, panels, set(shards)))), 12)
        for path in ("dist/bundle", "archives/lab/experiment"):
            self.assertTrue(list(violations({Path(path): 1}, {}, set())))

    def test_small_unknown_inputs_and_numbered_subdirectories(self):
        for name in (
            "bench/cases.rec",
            "crates/device/bench/data.blob",
            "experiments/batch/unusual",
        ):
            with self.subTest(name=name):
                self.assertTrue(list(violations({Path(name): 1}, {}, set())))
        shards = {
            Path(f"crates/burn/bench/set-{i}/table.tsv"): 90000 for i in range(12)
        }
        declared = {key: "Part of a series" for key in shards}
        self.assertIn("numbered", next(violations(shards, declared, set())))


class LocalStudy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        git(self.root, "init", "--quiet")
        (self.root / ".gitignore").write_text("/archives/lab/\n/dist/\n")
        (self.root / "bench").mkdir()
        self.raw = "bench/records/one.csv"
        inputs = self.root / "archives/lab/source"
        member = inputs / self.raw
        member.parent.mkdir(parents=True)
        member.write_text("trial,reward\n1,0\n")
        self.index = self.root / RETAINED
        self.index.parent.mkdir(parents=True)
        self.plan = {
            "id": "paired",
            "version": "2",
            "source": {"inventory": "bench/inputs.sha256"},
            "environment": "CPU",
            "protocols": ["bench/protocol.md"],
            "reproduce": ["python3 -BS bench/regenerate.py"],
            "files": [self.raw],
        }
        (self.root / "bench/inputs.sha256").write_text("inputs\n")
        (self.root / "bench/protocol.md").write_text("Balanced comparisons\n")
        self.cache = self.root / "archives/lab/cache"
        use_cache(self, self.cache)
        data, group = pack(self.root, inputs, self.plan)
        self.groups = [group]
        (self.root / MANIFEST).parent.mkdir()
        (self.root / MANIFEST).write_bytes(data)
        (self.root / INDEX).write_text(render(self.groups))
        self.summary = Path("bench/summary.csv")
        self.write_summary(50)
        rows = io.StringIO()
        writer = csv.writer(rows, delimiter="\t", lineterminator="\n")
        writer.writerow(["path", "role", "purpose"])
        for path in (MANIFEST, RETAINED):
            writer.writerow([path, "manifest", "Metadata"])
        writer.writerow([self.summary, "summary", "Accuracy"])
        self.index.write_text(rows.getvalue())
        git(self.root, "add", ".")

    def write_summary(self, size):
        (self.root / self.summary).write_bytes(b"1" * size)

    def test_package_stages_only_sources_and_leaves_the_cache_in_place(self):
        with study_sources(self.root, self.groups) as (tree, stored):
            self.assertTrue(stored)
            self.assertTrue((tree / MANIFEST).is_file())
            self.assertFalse((tree / self.raw).exists())
        self.assertFalse(tree.exists())
        with prepared(self.root, self.groups) as review:
            self.assertEqual((review / self.raw).read_text(), "trial,reward\n1,0\n")

    def test_mixed_source_revisions_stop_before_any_reader_runs(self):
        copy = shutil.copy2

        def change(source, destination):
            copy(source, destination)
            if source == self.root / self.summary:
                source.write_bytes(b"2" * 50)

        with (
            patch.object(shutil, "copy2", change),
            self.assertRaisesRegex(ValueError, "source changed during copy"),
            prepared(self.root, self.groups),
        ):
            self.fail("readers saw a mixed snapshot")

    def test_audit_distinguishes_absent_and_empty_files_without_a_cache(self):
        self.write_summary(0)
        unknown = self.root / "bench/new.tsv"
        unknown.write_bytes(b"trial\n")
        (self.root / "bench/source.rs").write_bytes(b" " * (LIMIT + 1))
        data = audit(self.root)
        rows = {item["path"]: item for item in data["files"]}
        self.assertNotIn("bench/source.rs", rows)
        self.assertEqual(rows["bench/new.tsv"]["working_bytes"], 6)
        self.assertIsNone(rows["bench/new.tsv"]["index_bytes"])
        self.assertIsNone(rows["bench/new.tsv"]["role"])
        summary = rows[str(self.summary)]
        self.assertEqual((summary["working_bytes"], summary["index_bytes"]), (0, 50))
        self.assertEqual((summary["role"], summary["purpose"]), ("summary", "Accuracy"))
        record = rows[self.raw]
        self.assertIsNone(record["working_bytes"])
        self.assertIsNone(record["index_bytes"])
        self.assertEqual(record["record_bytes"], len(b"trial,reward\n1,0\n"))
        self.assertEqual(data["review_datasets"][record["dataset"]], ["paired"])
        self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_audit_reports_record_still_in_git_after_local_migration(self):
        path = self.root / self.raw
        path.parent.mkdir()
        path.write_bytes(b"before\n")
        git(self.root, "add", self.raw)
        path.unlink()
        record = next(x for x in audit(self.root)["files"] if x["path"] == self.raw)
        self.assertEqual(record["dataset"], "paired")
        self.assertEqual(record["index_bytes"], 7)
        self.assertIsNone(record["working_bytes"])

    def test_staged_file_can_be_larger_than_working_file(self):
        self.write_summary(LIMIT + 1)
        git(self.root, "add", str(self.summary))
        self.write_summary(12)
        check(self.root)
        with self.assertRaisesRegex(ValueError, "1000001"):
            check(self.root, staged=True)
        git(self.root, "add", str(self.summary))
        self.write_summary(LIMIT + 1)
        check(self.root, staged=True)
        with self.assertRaisesRegex(ValueError, "1000001"):
            check(self.root)

    def test_staged_purpose_must_be_in_the_index(self):
        contents = self.index.read_text()
        self.index.write_text(contents.replace("Accuracy", ""))
        self.write_summary(EXPLAIN + 1)
        git(self.root, "add", ".")
        self.index.write_text(contents)
        with self.assertRaisesRegex(ValueError, "purpose"):
            check(self.root, staged=True)

    def test_run_checks_before_start_and_discards_the_copy_on_failure(self):
        message = f"from pathlib import Path; assert Path('{self.raw}').read_text().endswith('1,0\\n'); Path('bench/protocol.md').write_text('changed'); raise SystemExit(7)"
        cmd = ["--", sys.executable, "-BS", "-c", message]
        self.cache.rename(self.cache.with_name("moved"))
        with self.assertRaisesRegex(FileNotFoundError, "--group paired"):
            run(self.root, self.groups, cmd)
        self.cache.with_name("moved").rename(self.cache)
        self.assertEqual(run(self.root, self.groups, cmd), 7)
        self.assertEqual(
            (self.root / "bench/protocol.md").read_text(), "Balanced comparisons\n"
        )
        self.assertFalse((self.root / self.raw).exists())
        self.assertFalse(list((self.root / "archives/lab").glob("review-*")))

    def test_reviews_never_reuse_binaries_from_another_extraction(self):
        parent = self.root / "target" / "shared"
        parent.mkdir(parents=True)
        stale = parent / "stale"
        stale.write_text("old manifest path")
        script = """
import os
import sys
from pathlib import Path
build = Path(os.environ["CARGO_TARGET_DIR"])
assert build.parent == Path(sys.argv[1])
assert not list(build.iterdir())
assert Path(os.environ["ARBOLEARN_REVIEW_TREE"]) == Path.cwd()
(build / "artifact").touch()
raise SystemExit(int(sys.argv[2]))
"""
        with patch.dict(os.environ, CARGO_TARGET_DIR=str(parent)):
            for code in [0, 7]:
                cmd = [sys.executable, "-BS", "-c", script, str(parent), str(code)]
                self.assertEqual(run(self.root, self.groups, cmd), code)
                self.assertEqual(list(parent.iterdir()), [stale])
                self.assertEqual(stale.read_text(), "old manifest path")

    def test_a_raw_record_or_numbered_series_cannot_be_staged(self):
        tiny = self.root / "bench/trials.jsonl"
        tiny.write_bytes(b"{}\n")
        git(self.root, "add", ".")
        with self.assertRaisesRegex(ValueError, "unclassified"):
            check(self.root, staged=True)
        tiny.unlink()
        with self.index.open("a") as index:
            for number in range(11):
                name = f"bench/part-{number:03}.csv"
                (self.root / name).write_bytes(b"x" * 95000)
                index.write(f"{name}\tsummary\tTrial series\n")
        git(self.root, "add", "-A", ".")
        with self.assertRaisesRegex(ValueError, "numbered files"):
            check(self.root, staged=True)

    def test_protocol_and_index_changes_are_checked_in_the_staged_tree(self):
        protocol = self.root / "bench/protocol.md"
        protocol.write_text("Another protocol\n")
        git(self.root, "add", ".")
        protocol.write_text("Balanced comparisons\n")
        check(self.root)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            check(self.root, staged=True)
        (self.root / INDEX).write_text("Stale\n")
        git(self.root, "add", ".")
        with self.assertRaisesRegex(ValueError, "rebuild the index"):
            check(self.root, staged=True)

    def test_small_data_link_is_checked_without_inspecting_the_target(self):
        link = self.root / "bench/unknown.rec"
        link.symlink_to("nonexistent")
        git(self.root, "add", ".")
        for staged in (True, False):
            with self.assertRaisesRegex(ValueError, "unexpected data link"):
                check(self.root, staged=staged)

    def test_extracted_study_rejects_missing_records_or_changed_reader(self):
        # An extracted distribution is separate from a checkout or a populated cache.
        package = self.root / "dist/studies"
        (package / self.raw).parent.mkdir(parents=True)
        (package / MANIFEST).parent.mkdir(parents=True)
        (package / MANIFEST).write_bytes((self.root / MANIFEST).read_bytes())
        record = package / self.raw
        record.write_text("trial,reward\n1,0\n")
        reader = package / "bench/review.py"
        reader.write_text("print(1)\n")
        listing = package / "FILES.sha256"

        def inventory():
            listing.write_text(
                "".join(
                    f"{digest(path)}  {path.relative_to(package)}\n"
                    for path in (reader, package / MANIFEST, record)
                )
            )

        inventory()
        with prepared(package, self.groups) as tree:
            self.assertEqual(tree, package)
        extra = package / "bench/forgotten.py"
        extra.write_text("pass\n")
        with (
            self.assertRaisesRegex(ValueError, "unlisted"),
            prepared(package, self.groups),
        ):
            self.fail("unlisted code ran")
        extra.unlink()
        (self.root / "FILES.sha256").write_bytes(listing.read_bytes())
        with (
            self.assertRaisesRegex(ValueError, "checkout"),
            prepared(self.root, self.groups),
        ):
            self.fail("bypassed cache checks")
        reader.write_text("print(2)\n")
        with (
            self.assertRaisesRegex(ValueError, "FILES.sha256 digest changed"),
            prepared(package, self.groups),
        ):
            self.fail("changed reader ran")
        record.write_text("trial,reward\n1,1\n")
        inventory()
        with (
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
            prepared(package, self.groups),
        ):
            self.fail("changed record ran")
        record.unlink()
        with (
            self.assertRaisesRegex(ValueError, "expected regular file"),
            prepared(package, self.groups),
        ):
            self.fail("missing record was ignored")

    def test_collector_copy_checks_ordinary_source_files_without_records(self):
        path = Path("bench/solver.rs")
        inventory = Path("bench/test.sha256")
        (self.root / path).write_bytes(b"fn solver() {}\n")
        (self.root / inventory).write_text(f"{digest(self.root / path)}  {path}\n")
        group = dict(
            self.groups[0], id="compute-demo", source={"inventory": str(inventory)}
        )
        copy = self.root / "archives/lab/sources"
        export_sources(self.root, [group], copy)
        self.assertTrue((copy / path).is_file())
        (self.root / path).write_bytes(b"fn other() {}\n")
        other = copy.with_name("mismatched")
        with self.assertRaisesRegex(ValueError, "digest changed for bench/solver.rs"):
            export_sources(self.root, [group], other)
        self.assertFalse(other.exists())
        self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_study_export_selects_the_verified_description(self):
        from .catalog import CATALOG
        from .checkout import ORIGINAL, SHORTENED

        group = dict(
            self.groups[0], id="compute-demo", source={"inventory": "bench/demo.sha256"}
        )
        selection = self.root / "bench/demo.sha256"
        revised = CATALOG / "description.sha256"
        expected = {}
        for path in MEASURED:
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(SHORTENED)
            expected[path] = hashlib.sha256(ORIGINAL).hexdigest()
        (self.root / revised).parent.mkdir(parents=True, exist_ok=True)
        (self.root / revised).write_text(
            "".join(f"{digest(self.root / name)}  {name}\n" for name in expected)
        )
        selection.write_text(f"{digest(self.root / revised)}  {revised}\n")
        copy = self.root / "archives/lab/demo"
        with patch.dict(MEASURED, expected):
            export_sources(self.root, [group], copy, study="compute-demo")
            for path in expected:
                self.assertEqual((copy / path).read_bytes(), SHORTENED)
            with self.assertRaisesRegex(ValueError, "unknown dataset"):
                export_sources(
                    self.root, [group], copy.with_name("other"), study="compute-other"
                )
            with self.assertRaisesRegex(ValueError, "current"):
                export_sources(
                    self.root,
                    [group],
                    copy.with_name("other"),
                    current=True,
                    study="compute-demo",
                )

    def test_sources_reproduce_only_the_recorded_text_change_without_archives(self):
        name = Path("Cargo.toml")
        manifest = self.root / name
        current = b'description = "A Rust framework combining machine learning and generalized Monte Carlo tree search to make decisions on CPUs and GPUs."\n'
        old = b'description = "A Rust framework that combines machine learning and generalized Monte Carlo tree search for decision-making on CPUs and GPUs."\n'
        manifest.write_bytes(current)
        copy = self.root / "archives/lab/repeat"
        with patch.dict(MEASURED, {name: hashlib.sha256(old).hexdigest()}):
            export_sources(self.root, self.groups, copy)
            self.assertEqual((copy / name).read_bytes(), old)
            self.assertEqual(manifest.read_bytes(), current)
            self.assertFalse((copy / self.raw).exists())
            self.assertEqual(len(list(self.cache.iterdir())), 1)
            with self.assertRaisesRegex(ValueError, "new directory"):
                export_sources(self.root, self.groups, copy)
            manifest.write_bytes(current + b"version = '1.0'\n")
            other = copy.with_name("new-run")
            with self.assertRaisesRegex(ValueError, "beyond the description"):
                export_sources(self.root, self.groups, other)
            self.assertFalse(other.exists())
            export_sources(self.root, self.groups, other, current=True)
            self.assertEqual((other / name).read_bytes(), manifest.read_bytes())
            self.assertFalse((other / self.raw).exists())
            self.assertIn(
                f"{digest(manifest)}  Cargo.toml\n",
                (other / "SOURCES.sha256").read_text(),
            )
