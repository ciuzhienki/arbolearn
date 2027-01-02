"""Exercise the disposable live overlays without a build, crate cache or GPU."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage


class Stage(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_published_alias_keeps_live_inputs_and_restores_controls(self):
        work = self.root / "alias"
        script = stage.HERE.parent / "published/stage.py"
        subprocess.run(
            [sys.executable, "-BS", script, work, "--layout", "alias"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.assertFalse(list(work.rglob("*.rej")))
        # Cargo reorders both local packages and their dependencies on a
        # rename. Verify the original bytes, not just the declared names.
        for path, expected in (
            (
                "Cargo.lock",
                "d6f47442d9a70312a0d05d4ff28b62d5022fdd434740d1edd85c47fb987e6f60",
            ),
            (
                "burn/Cargo.lock",
                "82ff009ec77f7c39f294b96e70cec9de7903c6fd352d565276e7718ff863e5bb",
            ),
            (
                "device/Cargo.lock",
                "41a08b1e761463abd686f9a0dfc702d734c8850a9c9903c39980035af889408c",
            ),
            (
                "burn/bench/supervised/fixture.rs",
                "37154d3bc4de183abdd5ee303d5b1b23ce95d6208096374cc2d1828f144d2606",
            ),
        ):
            self.assertEqual(stage.digest(work / path), expected, path)
        self.assertIn(b'name = "mcts-burn"', (work / "burn/Cargo.toml").read_bytes())
        stage.check_controls(work)
        code = (work / stage.GROUPS).read_text()
        live = (work / stage.GROUPS.with_suffix("") / "live.rs").read_text()
        self.assertIn("batches.stage_from(", live)
        dynamic = code.split("fn stage_from(", 1)[1].split("Ok(refresh)", 1)[0]
        self.assertIn("self.inputs.as_ref().ok_or(Error::Dimensions)?", dynamic)
        self.assertIn("inputs.len() != slots.len()", dynamic)
        self.assertIn("slots.iter().zip(inputs)", dynamic)
        self.assertIn("refresh.push(dst, src.clone())?", dynamic)
        self.assertNotIn("return Ok(", dynamic)

    def test_moved_replay_is_checked_before_replacing_files(self):
        import prepare
        import replay_sources as replay

        with patch.object(prepare, "restore_replay"):
            stage.copy_tree(self.root)
        with (
            patch.object(replay, "ROOT", self.root),
            self.assertRaisesRegex(ValueError, "disposable"),
        ):
            replay.restore_replay(self.root)
        src = self.root / "burn/src/_capture/groups.rs"
        original = src.read_bytes()
        src.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "production replay"):
            replay.restore_replay(self.root)
        src.write_bytes(original)
        for field in (
            "GUARD_SHA",
            "SEPARATE",
            "API_SHA",
            "API_ARCHIVED",
            "CE_SHA",
            "CE_CURRENT",
            "CE_ARCHIVED",
            "CLOCK_SHA",
            "CLOCK_CURRENT",
            "CLOCK_ARCHIVED",
            "PATCH_SHA",
            "CURRENT",
            "RESTORED",
        ):
            with patch.object(replay, field, "wrong"), self.assertRaises(ValueError):
                replay.restore_replay(self.root)
            self.assertEqual(src.read_bytes(), original)
            self.assertFalse((self.root / stage.GROUPS).exists())
        probes = replay.restore_replay(self.root)
        self.assertEqual(set(probes), {"bridge.rs", "labelled/window.rs"})
        self.assertEqual(stage.snapshot(self.root), stage.SPLIT)
        self.assertEqual(replay.restore_replay(self.root), {})
        for file in replay.MOVED.keys() | replay.ADDED:
            self.assertFalse((self.root / "burn" / file).exists())

    def test_rename_rejects_unknown_input_before_reordering_imports(self):
        import prepare
        import replay_sources as replay

        with (
            patch.object(prepare, "restore_replay"),
            patch.object(prepare, "restore_format"),
        ):
            stage.copy_tree(self.root)
        first = self.root / "burn/bench/q_control.rs"
        original = first.read_bytes()
        for name in ("supervised.rs", "planning/_batch.rs"):
            with self.subTest(name=name):
                source = self.root / "burn/src" / name
                saved = source.read_bytes()
                source.write_bytes(saved + b"\n")
                with self.assertRaisesRegex(ValueError, "renamed replay source"):
                    replay.restore_format(self.root)
                self.assertEqual(first.read_bytes(), original)
                source.write_bytes(saved)
        for checksum in ("RENAME_SHA", "BATCH_SHA"):
            with self.subTest(checksum=checksum), patch.object(replay, checksum, "wrong"):
                with self.assertRaises(ValueError):
                    replay.restore_format(self.root)
                self.assertEqual(first.read_bytes(), original)
        replay.restore_format(self.root)
        replay.restore_replay(self.root)
        self.assertEqual(stage.snapshot(self.root), stage.SPLIT)

    def test_separate_guard_replays_and_reconstructs_the_timed_prototype(self):
        import prepare
        import replay_sources as replay

        with patch.object(prepare, "restore_replay"):
            stage.copy_tree(self.root)
        sections = replay.guard_sections()
        replay.apply_patch(self.root, replay.GUARD.read_bytes())
        for _, affected, _, archived in sections:
            self.assertEqual(replay.fingerprint(self.root, affected), archived)
        _, files, _, _ = sections[0]
        prototype = self.root / "prototype"
        for name in files:
            dest = prototype / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((self.root / name).read_bytes())
        change, _ = replay.checked_patch(
            replay.GUARD.with_name("prototype.patch").read_bytes(),
            "f60ed137c889cf4517ee5def4194d2bd535d3672069908091080c9b36d11090f",
        )
        replay.apply_patch(prototype, change)
        self.assertEqual(
            replay.fingerprint(prototype, files),
            "70755b2fb8e769746a0df53e332f137a426aac7e01863577b044754065510f0e",
        )
        replay.restore_replay(self.root)
        self.assertEqual(stage.snapshot(self.root), stage.SPLIT)

    def test_replay_accepts_earlier_api_revisions_of_the_merged_guard(self):
        import prepare
        import replay_sources as replay

        sections = replay.guard_sections()
        for start in range(1, len(sections)):
            with self.subTest(start=start):
                work = self.root / str(start)
                with patch.object(prepare, "restore_replay"):
                    stage.copy_tree(work)
                for change, affected, current, _ in reversed(sections[start:]):
                    self.assertEqual(replay.fingerprint(work, affected), current)
                    replay.apply_patch(work, change)
                replay.restore_replay(work)
                self.assertEqual(stage.snapshot(work), stage.SPLIT)

    def test_layout_rejects_an_unknown_weight_module_before_restoring_columns(self):
        stage.copy_tree(self.root)
        weights = self.root / "burn/src/_network/weights.rs"
        columns = self.root / "burn/bench/q_control/rolling/columns.rs"
        original = columns.read_bytes()
        weights.write_bytes(weights.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "MLP weight"):
            stage.restore_layout(self.root)
        self.assertEqual(columns.read_bytes(), original)

    def test_rejects_changed_inputs_and_overlays_before_patching(self):
        stage.copy_tree(self.root)
        self.assertEqual(stage.snapshot(self.root), stage.SPLIT)
        with patch.object(stage, "copy_tree"), patch.object(stage, "apply") as apply:
            with (
                patch.object(stage, "OVERLAYS", "unexpected"),
                self.assertRaisesRegex(ValueError, "overlay"),
            ):
                stage.copy_source(self.root)
            for name in (stage.GROUPS, "burn/src/_network.rs", "burn/src/_parallel.rs"):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "source revision"):
                    stage.copy_source(self.root)
                path.write_bytes(original)
            shared = self.root / stage.COLUMN
            source = shared.read_bytes()
            shared.write_bytes(source + b"\n")
            with self.assertRaisesRegex(ValueError, "shared replay column"):
                stage.copy_source(self.root)
            shared.write_bytes(source)
            stage.copy_source(self.root, cuda=False)
            self.assertEqual(stage.snapshot(self.root), stage.BEFORE)
            self.assertEqual(shared.read_bytes(), source)
            apply.assert_not_called()

    def test_mixed_profiler_revisions_do_not_bypass_worker_checks(self):
        stage.copy_controls(self.root)
        path = self.root / stage.TRAINING / "control_profile.py"
        path.write_bytes(path.read_bytes() + b"\n")
        with (
            patch.object(stage, "copy_controls"),
            patch.object(stage, "apply") as apply,
        ):
            with self.assertRaisesRegex(ValueError, "unexpected control_"):
                stage.install_controls(self.root)
            apply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
