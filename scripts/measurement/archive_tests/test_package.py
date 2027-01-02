"""Check streaming archives and both snapshots without any experimental data."""

import contextlib
import hashlib
import importlib.util
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..catalog import CATALOG, MANIFEST, current, datasets, digest
from ..checkout import MEASURED, ORIGINAL, SHORTENED
from ..fixtures import use_cache
from ..shared import archive
from ..snapshot import review, snapshot


def packager():
    path = Path(__file__).resolve().parents[2] / "package-alpha.py"
    module = importlib.util.spec_from_file_location("package_alpha", path)
    package = importlib.util.module_from_spec(module)
    with patch.object(sys, "path", [str(path.parent), *sys.path]):
        module.loader.exec_module(package)
    return package


class Packages(unittest.TestCase):
    def test_full_review_dispatches_every_compute_group_once(self):
        repo = Path(__file__).resolve().parents[3]
        listed = subprocess.check_output(
            [repo / "scripts/test/compute", "--list"], text=True
        ).splitlines()
        registered = {
            name.removeprefix("compute-"): group["review"]
            for name, group in datasets((repo / MANIFEST).read_bytes()).items()
            if name.startswith("compute-")
        }
        self.assertTrue(registered)
        self.assertCountEqual(registered.keys(), listed)
        for study, review_command in registered.items():
            self.assertEqual(review_command, f"scripts/test/compute {study}")

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()

    def test_study_package_omits_cargo_builds(self):
        package = packager()
        with contextlib.chdir(self.root):
            crate = Path("bench/compare")
            binary = crate / "target/release/compare"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"compiler output")
            source = crate / "Cargo.toml"
            source.touch()
            paths = set(package.study_files([], []))
            self.assertIn(source, paths)
            self.assertNotIn(binary, paths)

    def test_archive_streams_only_selected_files_and_repeats_exactly(self):
        package = packager()
        source = Path("src/lib.rs")
        raw = Path("bench/trials.txt")
        script = Path("scripts/test/reader")
        with (
            contextlib.chdir(self.root),
            patch.object(package, "sources", return_value=[source]),
            patch.object(package, "study_files", return_value=[script, raw]),
            patch.object(package, "quick_start", return_value=b"# Start\n"),
        ):
            for path in source, raw, script:
                path.parent.mkdir(parents=True)
                path.write_bytes(b"synthetic input\n" * 2000)
            for prefix in package.PREFIX, package.STUDIES:
                first, second = (Path(f"{prefix}-{i}.tar.gz") for i in (1, 2))
                with patch.object(Path, "read_bytes", side_effect=AssertionError):
                    package.build(prefix, first)
                    package.build(prefix, second)
                self.assertEqual(digest(first), digest(second))
                with self.assertRaises(FileExistsError):
                    package.build(prefix, first)
                with tarfile.open(first) as data:
                    if prefix == package.PREFIX:
                        self.assertEqual(
                            data.getnames(),
                            [f"{prefix}/README.md", f"{prefix}/{source}"],
                        )
                    else:
                        self.assertEqual(
                            data.getmember(f"{prefix}/{script}").mode, 0o755
                        )
                        listing = (
                            data.extractfile(f"{prefix}/FILES.sha256").read().decode()
                        )
                        lines = listing.splitlines()
                        self.assertEqual(len(lines), 4)
                        for line in lines:
                            checksum, name = line.split("  ")
                            stream = data.extractfile(f"{prefix}/{name}")
                            self.assertEqual(
                                checksum,
                                hashlib.file_digest(stream, "sha256").hexdigest(),
                            )
                        self.assertEqual(
                            data.extractfile(f"{prefix}/{raw}").read(), raw.read_bytes()
                        )

    def make_groups(self):
        use_cache(self, self.root / "cache")
        groups = []
        for number in (1, 2):
            files = []
            for index, data in enumerate((b"", bytes([number]) * 70001)):
                name = f"bench/set{number}/part{index}.csv"
                target = self.root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                files.append(name)
            group = {"id": f"set{number}", "files": files}
            archive.pack(group, self.root)
            groups.append(group)
        return groups

    def test_streamed_bundle_matches_local_members_without_a_second_copy(self):
        package = packager()
        groups = self.make_groups()
        names = [f["path"] for group in groups for f in group["files"]]
        with (
            contextlib.chdir(self.root),
            patch.object(package, "sources", return_value=[]),
            patch.object(package, "study_files", return_value=list(map(Path, names))),
            patch.object(package, "quick_start", return_value=b"# Start\n"),
        ):
            first = Path("extracted.tar.gz")
            second = Path("cached.tar.gz")
            package.build(package.STUDIES, first, groups=groups)
            Path("bench").rename("old")
            package.build(package.STUDIES, second, groups=groups, stored=True)
            self.assertFalse(Path("bench").exists())
            self.assertEqual(digest(first), digest(second))
            with tarfile.open(second) as archive:
                self.assertEqual(
                    archive.getnames(),
                    [
                        f"{package.STUDIES}/{name}"
                        for name in ("README.md", *names, "FILES.sha256")
                    ],
                )
                for group in groups:
                    for item in group["files"]:
                        stream = archive.extractfile(
                            f"{package.STUDIES}/{item['path']}"
                        )
                        self.assertEqual(
                            hashlib.file_digest(stream, "sha256").hexdigest(),
                            item["sha256"],
                        )

    def test_late_verification_failure_never_publishes_a_partial_package(self):
        package = packager()
        groups = self.make_groups()
        staged = self.root / "restored"
        staged.mkdir()
        tree = contextlib.nullcontext((staged, True))

        def check(*_):
            self.assertEqual(Path.cwd(), staged)

        with (
            contextlib.chdir(self.root),
            patch.object(sys, "argv", ["package-alpha.py", "--studies"]),
            patch.object(package, "sources", return_value=[]),
            patch.object(package, "study_files", return_value=[]),
            patch.object(package, "quick_start", return_value=b"# Start\n"),
            patch.object(package, "MANIFEST", Path("catalog")),
            patch.object(package, "datasets", return_value=dict(enumerate(groups))),
            patch.object(package, "study_sources", return_value=tree),
            patch.object(package, "check_targets", side_effect=check) as validate,
        ):
            Path("catalog").touch()
            invalid = patch.dict(groups[-1]["files"][-1], sha256="0" * 64)
            with invalid, self.assertRaisesRegex(ValueError, "SHA-256"):
                package.main()
            self.assertEqual(list(Path("dist").iterdir()), [])
            package.main()
            validate.assert_called_once()

    def test_original_commitments_must_match_before_streaming(self):
        package = packager()
        listing = self.root / "records.sha256"
        record = self.root / "grid.tsv"
        records = {record: {"sha256": "a" * 64}}
        valid = "a" * 64 + "  grid.tsv\n"
        listing.write_text(valid)
        self.assertEqual(list(package.commitments(listing, records)), [record])
        self.assertFalse(record.exists())
        for text in (
            "",
            valid * 2,
            "b" * 64 + "  grid.tsv",
            "invalid  grid.tsv",
            "a" * 64 + "  ",
            "a" * 64 + "  ..",
            "a" * 64 + "  sub/grid.tsv",
        ):
            with self.subTest(text=text):
                listing.write_text(text)
                with self.assertRaises(ValueError):
                    list(package.commitments(listing, records))

    def test_catalog_requires_the_original_inventories_and_every_record(self):
        package = packager()
        refresh = Path("bench/compare/training/quality/refresh")
        system = refresh / "decisions/system"
        with contextlib.chdir(self.root):
            system.mkdir(parents=True)
            records = {
                system / "sample.tsv": {"sha256": "a" * 64},
                system / "setup.tsv": {"sha256": "b" * 64},
            }
            with self.assertRaisesRegex(ValueError, "records.sha256"):
                list(package.study_inventories(records))
            (system / "records.sha256").write_text("a" * 64 + "  sample.tsv\n")
            with self.assertRaisesRegex(ValueError, "setup-records.sha256"):
                list(package.study_inventories(records))
            (system / "setup-records.sha256").write_text("b" * 64 + "  setup.tsv\n")
            self.assertTrue(records.keys() <= set(package.study_inventories(records)))
            records[system / "extra.tsv"] = {"sha256": "c" * 64}
            with self.assertRaisesRegex(ValueError, "missing from original"):
                list(package.study_inventories(records))

    def test_the_package_checked_is_the_one_published(self):
        package = packager()
        observed = []

        def check(path, prefix):
            self.assertEqual(prefix, package.PREFIX)
            self.assertFalse((self.root / "dist" / path.name).exists())
            observed.append((path.stat().st_ino, digest(path)))

        with (
            contextlib.chdir(self.root),
            patch.object(sys, "argv", ["package-alpha.py"]),
            patch.object(package, "sources", return_value=[]),
            patch.object(package, "quick_start", return_value=b"# Start\n"),
            patch.object(
                package, "check_targets", side_effect=ValueError("missing")
            ) as verify,
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                package.main()
            self.assertEqual(list(Path("dist").iterdir()), [])
            verify.side_effect = check
            package.main()
            archive = Path("dist/arbolearn-alpha.tar.gz")
            self.assertEqual(observed, [(archive.stat().st_ino, digest(archive))])
            checksum = archive.with_name(archive.name + ".sha256")
            self.assertEqual(
                checksum.read_text(), f"{digest(archive)}  {archive.name}\n"
            )

    def test_repackaging_keeps_the_verified_tree_read_only(self):
        package = packager()
        tree = self.root / "extracted"
        tree.mkdir()
        (tree / "FILES.sha256").touch()
        with (
            contextlib.chdir(tree),
            patch.object(sys, "argv", ["package-alpha.py", "output"]),
            patch.object(sys, "stderr"),
            self.assertRaises(SystemExit),
        ):
            package.main()
        self.assertEqual(list(tree.iterdir()), [tree / "FILES.sha256"])

    def test_publication_installs_the_complete_checksum_before_the_archive(self):
        package = packager()
        archive = self.root / "studies.tar.gz"
        checksum = self.root / "studies.tar.gz.sha256"
        candidate = self.root / "temporary" / archive.name
        candidate.parent.mkdir()
        candidate.write_bytes(b"complete package")
        line = f"{digest(candidate)}  {archive.name}\n"
        link = os.link

        def interrupt(src, dst):
            if dst == archive:
                self.assertEqual(checksum.read_text(), line)
                raise KeyboardInterrupt
            link(src, dst)

        with patch.object(os, "link", interrupt), self.assertRaises(KeyboardInterrupt):
            package.publish(candidate, archive, checksum)
        self.assertFalse(archive.exists())
        self.assertFalse(checksum.exists())
        self.assertEqual((candidate.parent / checksum.name).read_text(), line)

    def test_publication_cannot_replace_a_racing_builder(self):
        package = packager()
        archive = self.root / "studies.tar.gz"
        checksum = self.root / "studies.tar.gz.sha256"
        for rival in (archive, checksum):
            with (
                self.subTest(rival=rival),
                tempfile.TemporaryDirectory(dir=self.root) as work,
            ):
                candidate = Path(work) / archive.name
                candidate.write_bytes(b"our package")
                rival.write_bytes(b"earlier output")
                with self.assertRaises(FileExistsError):
                    package.publish(candidate, archive, checksum)
                self.assertEqual(rival.read_bytes(), b"earlier output")
                rival.unlink()
                self.assertFalse(archive.exists())
                self.assertFalse(checksum.exists())

    def test_failed_sync_leaves_both_names_unused(self):
        package = packager()
        archive = self.root / "studies.tar.gz"
        checksum = self.root / "studies.tar.gz.sha256"
        candidate = self.root / "temporary" / archive.name
        candidate.parent.mkdir()
        candidate.write_bytes(b"complete package")
        with (
            patch.object(os, "fsync", side_effect=[None, OSError("disk full")]),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            package.publish(candidate, archive, checksum)
        self.assertFalse(archive.exists())
        self.assertFalse(checksum.exists())

    def fixture(self):
        directory = self.root / CATALOG
        directory.mkdir(parents=True)
        old = directory / "compute.sha256"
        new = directory / "description.sha256"
        for name in MEASURED:
            source = self.root / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(ORIGINAL)
        old.write_text(
            "".join(f"{digest(self.root / name)}  {name}\n" for name in MEASURED)
        )
        checksum = hashlib.sha256(SHORTENED).hexdigest()
        new.write_text("".join(f"{checksum}  {name}\n" for name in MEASURED))
        study = Path("bench/compare/compute/width/example")
        script = self.root / study / "review.py"
        script.parent.mkdir(parents=True)
        script.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            f"assert Path('Cargo.toml').read_bytes() == {SHORTENED!r}\n"
            "assert not Path('unrelated').exists()\n"
            "assert sys.argv[1::2] == ['--records', '--sources']\n"
            "assert (Path(sys.argv[2]) / 'observation').read_bytes() == b'1'\n"
            "Path('scratch').touch()\n"
        )
        inventory = directory / "example.sha256"
        inventory.write_text(
            "".join(
                f"{digest(p)}  {p.relative_to(self.root)}\n" for p in (new, old, script)
            )
        )
        return study

    def test_later_inputs_never_change_the_historical_tree(self):
        self.fixture()
        copy = self.root / "later"
        snapshot(self.root, copy, "example")
        for name in MEASURED:
            self.assertEqual((copy / name).read_bytes(), SHORTENED)
            self.assertEqual((self.root / name).read_bytes(), ORIGINAL)
        (self.root / "Cargo.toml").write_bytes(ORIGINAL + b"extra")
        with self.assertRaisesRegex(ValueError, "digest changed"):
            snapshot(self.root, self.root / "changed", "example")

    def test_post_opening_snapshot_replays_the_exact_optimized_code(self):
        from ..checkout import AFTER, BEFORE, OPENING, QUOTA, restore_halving

        self.fixture()
        repo = Path(__file__).resolve().parents[3]
        for path in QUOTA, OPENING:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_bytes((repo / current(path)).read_bytes())
        restore_halving(self.root)
        common = self.root / CATALOG / "compute.sha256"
        with common.open("a") as stream:
            stream.write(f"{BEFORE}  {QUOTA}\n")
        code = CATALOG / "opening-code.sha256"
        (self.root / code).write_text(f"{AFTER}  {QUOTA}\n")
        inventory = self.root / CATALOG / "example.sha256"
        paths = [
            common.relative_to(self.root),
            CATALOG / "description.sha256",
            code,
            OPENING,
        ]
        inventory.write_text("".join(f"{digest(self.root / p)}  {p}\n" for p in paths))
        copy = self.root / "optimized"
        snapshot(self.root, copy, "example")
        self.assertEqual(digest(copy / QUOTA), AFTER)
        self.assertEqual(digest(self.root / QUOTA), BEFORE)
        # Editing the transition digest invalidates the frozen inputs.
        (self.root / code).write_text(f"{BEFORE}  {QUOTA}\n")
        with self.assertRaisesRegex(ValueError, "digest changed"):
            snapshot(self.root, self.root / "edited", "example")

    def test_each_reader_uses_its_own_sources_and_the_original_records(self):
        study = self.fixture()
        (self.root / "unrelated").touch()
        records = self.root / study / "records"
        records.mkdir()
        (records / "observation").write_bytes(b"1")
        review(self.root, study / "review.py", ["--sources"])
        (records / "arm").mkdir()
        (records / "observation").rename(records / "arm/observation")
        review(self.root, study / "review.py", ["--sources"], "arm")
        with self.assertRaisesRegex(ValueError, "invalid repository path"):
            review(self.root, study / "review.py", [], "../arm")
        self.assertFalse((self.root / "scratch").exists())
        (self.root / study / "review.py").write_text("")
        with self.assertRaisesRegex(ValueError, "digest changed"):
            review(self.root, study / "review.py", [])

    def test_study_must_bind_both_shared_inventories(self):
        self.fixture()
        listing = self.root / CATALOG / "example.sha256"
        lines = listing.read_text().splitlines(keepends=True)
        for index in (0, 1):
            listing.write_text(
                "".join(line for i, line in enumerate(lines) if i != index)
            )
            with self.assertRaisesRegex(ValueError, "missing shared"):
                snapshot(self.root, self.root / f"incomplete{index}", "example")

    def test_follow_up_requires_the_same_verified_sources_and_records(self):
        study = self.fixture()
        records = self.root / study / "records"
        records.mkdir()
        (records / "observation").write_bytes(b"1")
        other = study.parent / "response/review.py"
        source = self.root / other
        source.parent.mkdir()
        source.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "assert Path('scratch').is_file()\n"
            "assert sys.argv[1::2] == ['--records']\n"
            "assert (Path(sys.argv[2]) / 'observation').read_bytes() == b'1'\n"
        )

        last = study / "costs.py"
        costs = self.root / last
        costs.write_text("from pathlib import Path\nassert Path('checked').is_file()\n")
        with source.open("a") as script:
            script.write("Path('checked').touch()\n")

        def run():
            review(self.root, study / "review.py", ["--sources"], also=[other, last])

        with self.assertRaisesRegex(ValueError, "missing follow-up"):
            run()
        with (self.root / CATALOG / "example.sha256").open("a") as inventory:
            inventory.write(f"{digest(source)}  {other}\n")
        with self.assertRaisesRegex(ValueError, "missing follow-up"):
            run()
        with (self.root / CATALOG / "example.sha256").open("a") as inventory:
            inventory.write(f"{digest(costs)}  {last}\n")
        run()
        source.write_text("")
        with self.assertRaisesRegex(ValueError, "digest changed"):
            run()
