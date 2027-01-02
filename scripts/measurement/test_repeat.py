"""Keep fresh collections separate from cached replays and multi-host fragments."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .catalog import MANIFEST, datasets
from .repeat import RECIPES, affinity_inputs, environment, opening, recipe

ROOT = Path(__file__).resolve().parents[2]


class CollectorTests(unittest.TestCase):
    def test_registered_commands_are_complete_and_unchanged(self):
        catalog = datasets((ROOT / MANIFEST).read_bytes())
        for name in RECIPES:
            with self.subTest(name=name):
                group = catalog["compute-" + name]
                text = recipe(group)
                subprocess.run(["bash", "-n"], input=text, text=True, check=True)
                with self.assertRaisesRegex(ValueError, "unrecognized collection"):
                    recipe({**group, "reproduce": [*group["reproduce"], "false"]})
        with self.assertRaisesRegex(ValueError, "unrecognized collection"):
            recipe(catalog["compute-opening"])

    def test_pinned_recipes_respect_the_cpu_set(self):
        with patch.dict(os.environ, {"CPU": "40", "RUST_TEST_THREADS": "1"}):
            env = environment(ROOT, "execution", {7, 9})
            self.assertEqual(env["CPU"], "7")
            self.assertEqual(env["cpu"], "7")
            self.assertEqual(env["RUST_TEST_THREADS"], "1")
            self.assertEqual(env["CARGO_NET_OFFLINE"], "true")
            self.assertEqual(
                environment(ROOT, "barriers", {3})["RUST_TEST_THREADS"], "2"
            )
        with self.assertRaisesRegex(ValueError, "pins CPUs"):
            environment(ROOT, "propagation", {3, 5})
        with self.assertRaisesRegex(ValueError, "pins CPU 5"):
            environment(ROOT, "blocks", {0, 1})
        with patch(f"{__package__}.repeat.core", side_effect=lambda x: (x % 3, 0)):
            with self.assertRaisesRegex(ValueError, "three separate physical"):
                environment(ROOT, "affinity", {0, 1, 3})
            environment(ROOT, "affinity", {0, 1, 2})

    def test_affinity_gets_only_the_registered_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "study"
            prefix = Path("bench/compare/compute/parallel/affinity/records")
            old = root / "inputs" / prefix
            (old / "input").mkdir(parents=True)
            (old / "closed.json").write_text("old reply")
            names = ("development.txt", "labels.tsv", "final.f32")
            for name in names:
                (old / "input" / name).write_text(name)
            with patch(f"{__package__}.repeat.inspect") as inspect:
                affinity_inputs(source, "group")
                inspect.assert_called_once_with("group", root / "inputs")
            new = source / prefix
            self.assertEqual(list(new.iterdir()), [new / "input"])
            self.assertCountEqual(
                (f.read_text() for f in (new / "input").iterdir()), names
            )

    def test_cuda_monitor_uses_a_separate_physical_core(self):
        with (
            patch(f"{__package__}.repeat.core", side_effect=lambda x: (x % 2, 0)),
            patch.dict(os.environ, {"LD_LIBRARY_PATH": "/lib", "RELEASE_LOG": ""}),
        ):
            for name in ("hostgraph", "sessions", "tailbatch"):
                env = environment(ROOT, name, {0, 2, 3})
                self.assertEqual(
                    (env["CPU"], env["SAMPLER"], env["SENSOR"]), ("0", "3", "3")
                )
                with self.assertRaisesRegex(ValueError, "second physical core"):
                    environment(ROOT, name, {2, 4})

    def test_opening_joins_only_complete_arms_and_preserves_the_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            records = root / "records"
            for host, names in (
                ("x86", ("audit", "sham", "clock", "games")),
                ("arm", ("audit", "sham", "clock", "matches")),
                ("switch", ("switch",)),
            ):
                part = records / host
                part.mkdir(parents=True)
                for key in names:
                    (part / f"{key}.tsv").write_text(host + " " + key)
            source = root / "source"
            source.mkdir()
            with patch("subprocess.run") as run:
                opening(source, "review", records, {})
                run.assert_called_once()
                self.assertEqual(
                    (root / "joined/x86/switch.tsv").read_text(), "switch switch"
                )
                self.assertEqual(
                    (root / "joined/arm/matches.tsv").read_text(), "arm matches"
                )
                self.assertFalse((records / "x86/switch.tsv").exists())
                with self.assertRaisesRegex(ValueError, "choose a new"):
                    opening(source, "x86", records, {"cpu": "0"})
                run.assert_called_once()
