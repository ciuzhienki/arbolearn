"""Check exact, independent source revisions in disposable study exports."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .catalog import CATALOG, digest
from .catalog import current as deployed


class StudySources(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()

    def test_historical_copy_excludes_only_verified_later_modules(self):
        from . import relocation

        module = Path("src/later.rs")
        earlier = Path("src/earlier.rs")
        (self.root / "src").mkdir()
        (self.root / earlier).write_text("original")
        old = digest(self.root / earlier)

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.root, text=True
            ).strip()

        git("init", "-q")
        git("add", str(earlier))
        base = git("write-tree")
        for path in (module, earlier):
            (self.root / path).write_text("current")
        new = digest(self.root / module)

        def export(name, listing):
            tree = self.root / name
            shutil.copytree(self.root / "src", tree / "src")
            # The synthetic input always starts with crates/bench, even if this suite runs inside an already restored checkout.
            layout = Path("crates") / CATALOG / relocation.LAYOUT.name
            receipt = tree / layout
            receipt.parent.mkdir(parents=True)
            receipt.write_text(listing)
            with patch.multiple(relocation, BASE=base, LAYOUT=layout):
                relocation.restore_sources(self.root, tree)
            return tree

        entry = f"- {new}  {module}\n"
        mapping = relocation.revisions(lambda _: entry.encode())
        self.assertEqual(relocation.measured(module, b"current", mapping), new)
        tree = export("export", entry + f"{old} {new}  {earlier}\n")
        self.assertFalse((tree / module).exists())
        self.assertEqual(digest(tree / earlier), old)
        self.assertEqual(digest(self.root / module), new)
        self.assertEqual(digest(self.root / earlier), new)
        with self.assertRaisesRegex(ValueError, "unexpected original"):
            export("present", f"- {new}  {earlier}\n")
        with self.assertRaisesRegex(ValueError, "modified migration"):
            export("changed", f"- {old}  {module}\n")
        for path in ("bench/test.rs", "src/record.tsv", "crates/envs/examples/a.rs"):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, "invalid moved"),
            ):
                export("invalid-" + Path(path).stem, f"- {new}  {path}\n")

    def test_go_workspace_reverts_only_in_disposable_historical_copies(self):
        from . import relocation

        tree = self.root / "copy"
        original = Path("bench/src/go.rs")
        player = tree / deployed(original)
        if player == tree / original:
            self.skipTest("already in a historical layout")
        manifest = tree / "crates/bench/go/Cargo.toml"
        adapter = tree / "crates/bench/compare/src/othello/adapter.rs"
        unchanged = tree / "crates/bench/runner/src/bin/recurrent.rs"
        for p in (player, manifest, adapter, unchanged):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(p.name)
        old = self.root / "old"
        old.write_bytes(b"measured")
        record = tree / relocation.LAYOUT
        record.parent.mkdir(parents=True)
        record.write_text(
            f"{digest(old)} {digest(player)}  {original}\n"
            f"- {digest(manifest)}  bench/go/Cargo.toml\n"
            f"- {digest(adapter)}  bench/compare/src/othello/adapter.rs\n"
        )
        with patch.object(
            relocation, "originals", return_value={original: old.read_bytes()}
        ):
            relocation.restore_sources(self.root, tree)
        self.assertEqual((tree / original).read_bytes(), b"measured")
        self.assertEqual(
            (tree / "bench/src/bin/recurrent.rs").read_text(), "recurrent.rs"
        )
        self.assertFalse((tree / "bench/go/src/go.rs").exists())
        self.assertFalse((tree / "bench/runner/src/bin/recurrent.rs").exists())
        self.assertFalse((tree / "bench/go/Cargo.toml").exists())
        self.assertFalse((tree / "bench/compare/src/othello/adapter.rs").exists())

    def test_moved_checks_restore_only_in_measured_copies(self):
        from . import checkout, layout
        from .catalog import RETAINED

        shipped = self.root / "source"
        paths = {layout.CONDITIONING / "checks" / f for f in layout.CHECKS}
        for path in paths:
            (shipped / path).parent.mkdir(parents=True, exist_ok=True)
            (shipped / path).write_text(path.name)
        (shipped / RETAINED).parent.mkdir(parents=True)
        name = layout.CONDITIONING / "exploration.tsv"
        moved = layout.CONDITIONING / "checks" / name.name
        (shipped / RETAINED).write_text(f"{moved}\tsummary\tpilot\n")
        paths.add(RETAINED)
        with patch.object(checkout, "source_files", return_value=paths):
            for measured in (False, True):
                tree = self.root / str(measured)
                checkout.copy_sources(shipped, tree, [], measured=measured)
                label = name if measured else moved
                self.assertEqual((tree / moved.parent).exists(), not measured)
                self.assertEqual(
                    (tree / RETAINED).read_text(), f"{label}\tsummary\tpilot\n"
                )
                for path in paths - {RETAINED}:
                    old = layout.CONDITIONING / path.name
                    self.assertEqual(
                        (tree / (old if measured else path)).read_text(), path.name
                    )
                    self.assertFalse((tree / (path if measured else old)).exists())
                    self.assertTrue((shipped / path).is_file())
            paths.add(layout.CONDITIONING / "test_value.py")
            (shipped / layout.CONDITIONING / "test_value.py").write_text("keep")
            with self.assertRaisesRegex(ValueError, "mixed conditioning checks"):
                checkout.copy_sources(shipped, self.root / "both", [], measured=True)
            self.assertEqual(
                (shipped / layout.CONDITIONING / "test_value.py").read_text(), "keep"
            )
            paths.remove(layout.CONDITIONING / "test_value.py")
            paths.remove(moved)
            with self.assertRaisesRegex(ValueError, "mixed conditioning checks"):
                checkout.copy_sources(shipped, self.root / "partial", [], measured=True)

    def test_study_copy_restores_the_original_allocation(self):
        from . import checkout
        from .checkout import copy_sources

        repo = Path(__file__).resolve().parents[2]
        quota = Path("src/search/_root/_quota.rs")
        change = Path("bench/compare/compute/width/opening/candidate.patch")
        original = "b84fe9a2ef709bd02148710c699e570e6108ae37c96e56b5c57bfae563a2e55b"
        collector = self.root / "collector"
        for path in [quota, change]:
            (collector / path).parent.mkdir(parents=True)
            (collector / path).write_bytes((repo / deployed(path)).read_bytes())
        # The ordinary suite can itself run inside a measured checkout.
        if digest(collector / quota) == original:
            subprocess.run(
                ["git", "apply", str(change)],
                cwd=collector,
                check=True,
                env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(self.root)),
            )
        current = digest(collector / quota)
        self.assertNotEqual(current, original)
        measured = self.root / "measured"
        fresh = self.root / "fresh"
        with patch.object(checkout, "source_files", return_value=(quota, change)):
            copy_sources(collector, measured, [], measured=True)
            self.assertEqual(digest(measured / quota), original)
            self.assertEqual(digest(collector / quota), current)
            copy_sources(collector, fresh, [], measured=False)
            self.assertEqual(digest(fresh / quota), current)
            (collector / change).write_bytes(b"unexpected patch")
            with self.assertRaisesRegex(ValueError, "patch"):
                copy_sources(collector, self.root / "tampered", [], measured=True)
            (collector / quota).write_bytes(b"unrelated change")
            with self.assertRaisesRegex(ValueError, "quota"):
                copy_sources(collector, self.root / "unknown", [], measured=True)

    def test_study_copy_preserves_the_original_inference_cost(self):
        from . import checkout

        repo = Path(__file__).resolve().parents[2]
        marker = CATALOG / "inference-code.sha256"
        change = CATALOG / "inference.patch"
        files = {marker, change}
        for row in (repo / deployed(marker)).read_text().splitlines():
            files.add(Path(row.split("  ", 1)[1]))
        collector = self.root / "collector"
        for path in files:
            (collector / path).parent.mkdir(parents=True, exist_ok=True)
            (collector / path).write_bytes((repo / deployed(path)).read_bytes())

        example = Path("crates/burn/examples/average.rs")
        if b"QPolicy::from_model(" not in (collector / example).read_bytes():
            subprocess.run(
                ["git", "apply", str(change)],
                cwd=collector,
                check=True,
                env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(self.root)),
            )
        measured = self.root / "prior"
        current = self.root / "today"
        with patch.object(checkout, "source_files", return_value=files):
            checkout.copy_sources(collector, measured, [], measured=True)
            self.assertIn(b"Dqn::new(model,", (measured / example).read_bytes())
            checkout.copy_sources(collector, current, [], measured=False)
            checkout.verify_inventory(current, marker)
            checkout.verify_inventory(collector, marker)
            checkout.study_revision(measured, files)
            checkout.verify_inventory(measured, marker)
            (collector / change).write_bytes(b"untrusted change")
            with self.assertRaisesRegex(ValueError, "patch"):
                checkout.copy_sources(
                    collector, self.root / "rejected", [], measured=True
                )
            (collector / change).write_bytes((repo / deployed(change)).read_bytes())
            (collector / example).write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "inference"):
                checkout.copy_sources(
                    collector, self.root / "unknown", [], measured=True
                )

    def test_a_study_selects_only_the_revisions_it_measured(self):
        from . import checkout, library

        repo = Path(__file__).resolve().parents[2]
        if (repo / library.LISTING).is_file():
            self.skipTest("uses the original library in scripts/test/measurements --full")
        changes = [r for r in checkout.REVISIONS if r.name != "inference"]
        files = set()
        shipped = self.root / "source"
        prior = repo / deployed(
            "bench/compare/compute/width/screening/permanent/prior.py"
        )
        library = repo
        if prior.is_file() and (repo / "src/rl/mdp/_lookahead/_fixed.rs").is_file():
            library = self.root / "previous"
            subprocess.run([sys.executable, "-BS", prior, library], check=True)
        for change in changes:
            paths = {change.marker, change.patch}
            for row in (repo / deployed(change.marker)).read_text().splitlines():
                paths.add(Path(row.split("  ", 1)[1]))
            for path in paths - files:
                if path in change.added and not (repo / deployed(path)).exists():
                    continue  # An extracted historical checkout.
                (shipped / path).parent.mkdir(parents=True, exist_ok=True)
                tree = library if path.parts[0] == "src" else repo
                data = (tree / deployed(path)).read_bytes()
                if path.as_posix().endswith("/endpoints/measure/worker.rs"):
                    data = data.replace(
                        b"../" * 7 + b"examples/", b"../" * 6 + b"examples/"
                    )
                (shipped / path).write_bytes(data)
            files.update(paths)

        # This tiny fixture has no pre-move checkout or Git history.
        # Restore the inputs to the earlier chain. The added guide is absent from that inventory but required by the reverse patch.
        guide = Path("src/root/_posterior/guide.rs")
        if (repo / guide).is_file():
            shutil.copyfile(repo / guide, shipped / guide)
            checkout.apply_checked(
                shipped,
                repo
                / deployed(
                    "bench/compare/compute/parallel/feedback/batch/guide/guide.patch"
                ),
                "182258978186180170411e188cc35a4f26b35ae95f2a397be18ff7e94ec4849b",
                forward=False,
            )
            self.assertFalse((shipped / guide).exists())
        bounds = shipped / "src/search/_bounds.rs"
        if (
            digest(bounds)
            == "5532a2cdbf90bc90b3dd6fea1d0de58d34e0fdbfd501987e6efcbb9afafafdbe"
        ):
            bounds.write_bytes(
                bounds.read_bytes().replace(b"let minus = |x: f64|", b"let minus = |x|")
            )
        kernel = shipped / "crates/device/src/kernel/revalue.rs"
        point = repo / deployed("bench/compare/compute/parallel/point")
        if (
            digest(kernel)
            == "5e92b4127484681a25a06e6afccdb5fabbd099d4417bafbe9aba7959ddaf0eea"
        ):
            checkout.apply_checked(
                shipped,
                point / "visits.patch",
                "6295da2de803a9e907c8c64b579db0e64ce1a66a48dc5f007f1bab1199d34c73",
                forward=False,
            )
        if b"publish: bool" in kernel.read_bytes():
            checkout.apply_checked(
                shipped,
                point / "reader.patch",
                "d5e38078257b410015a96d50be891d2fdfb4394cd10695db32bcc29626f32d09",
                forward=False,
            )

        def paths_in(tree, _):
            return {p for p in files if (tree / p).is_file()}

        base = self.root / "base"
        with patch.object(checkout, "source_files", side_effect=paths_in):
            checkout.copy_sources(shipped, base, [], measured=True)
        for omitted in ("bounded", "magnitude"):
            with self.subTest(omitted=omitted):
                # The bounded prototype also replaces traversal and revaluation.
                exclude = {omitted} if omitted == "bounded" else {omitted, "spread"}
                selected = [c for c in changes if c.name not in exclude]
                self.assertEqual(
                    {c.name for c in selected},
                    {
                        "constant",
                        "expectation",
                        "menus",
                        "bounded",
                        "sum",
                        "owned",
                        "labels",
                        "traces",
                        "magnitude",
                        "teaching",
                        "projection",
                        "discoveries",
                        "spread",
                    }
                    - exclude,
                )
                tree = self.root / omitted
                shutil.copytree(base, tree)
                for change in selected:
                    checkout.restore_revision(tree, change, forward=True)
                    checkout.verify_inventory(tree, change.marker)
                # Both variants of expectation.rs must restore the same base.
                old = self.root / (omitted + "-previous")
                with patch.object(checkout, "source_files", side_effect=paths_in):
                    checkout.copy_sources(tree, old, [], measured=True)
                self.assertEqual(
                    digest(base / "crates/device/src/kernel/expectation.rs"),
                    digest(old / "crates/device/src/kernel/expectation.rs"),
                )
                self.verify_selection(tree, old, selected)

    def verify_selection(self, tree, old, changes):
        from . import checkout

        files = {path for c in changes for path in (c.marker, c.patch)}
        earlier = {c.before for c in changes}
        for change in changes:
            if change.after not in earlier:
                checkout.verify_inventory(tree, change.marker)
            with self.assertRaises(ValueError):
                checkout.verify_inventory(old, change.marker)
        by_name = {c.name: c for c in changes}
        last = by_name["projection"]
        with self.assertRaisesRegex(ValueError, "missing teaching revision"):
            checkout.study_revision(old, {last.marker, last.patch})
        first, *later = changes
        with self.assertRaisesRegex(ValueError, "missing constant patch"):
            checkout.study_revision(old, {first.marker})
        checkout.study_revision(old, {first.marker, first.patch})
        checkout.verify_inventory(old, first.marker)
        for change in later:
            with self.assertRaises(ValueError):
                checkout.verify_inventory(old, change.marker)
        modules = [change for change in later if change.added]
        self.assertEqual(
            {c.name for c in modules},
            {"menus", "bounded", "sum", "discoveries", "spread"} & by_name.keys(),
        )
        self.assertEqual(len(by_name["discoveries"].added), 3)
        requested = files.copy()
        for change in modules:
            requested.difference_update([change.patch, change.marker])
        for change in modules:
            for module in change.added:
                self.assertFalse((old / module).exists())
                self.assertTrue((tree / module).is_file())
            requested.add(change.marker)
            with self.assertRaisesRegex(ValueError, f"missing {change.name} patch"):
                checkout.study_revision(old, requested)
            requested.add(change.patch)
            for module in change.added:
                (old / module).parent.mkdir(parents=True, exist_ok=True)
                (old / module).write_text("// unrelated content")
                with self.assertRaisesRegex(
                    ValueError, f"unexpected {change.name} sources"
                ):
                    checkout.study_revision(old, requested)
                (old / module).unlink()
            checkout.study_revision(old, requested)
            for module in change.added:
                self.assertEqual(digest(tree / module), digest(old / module))
        # Check the intermediate snapshot and both directions of the overlapping patches.
        checkout.study_revision(old, files)
        checkout.verify_inventory(old, last.marker)
        checkout.restore_revision(old, last, forward=False)
        checkout.verify_inventory(old, by_name["teaching"].marker)
        checkout.study_revision(old, files)
        for change in changes:
            if change.after not in earlier:
                checkout.verify_inventory(old, change.marker)
            (old / change.marker).write_bytes(b"untrusted inventory")
            with self.assertRaisesRegex(ValueError, "inventory"):
                checkout.restore_revision(old, change, forward=False)
