"""Offline generator tests. No compiler, weights, device, or runner are needed."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import instrument as gen


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name).resolve()
        self.checkout = self.temp / 'checkout "local" with spaces É'
        for path in gen.inputs():
            dest = self.checkout / path.relative_to(gen.ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
        swap = patch.object(gen, "ROOT", self.checkout)
        swap.start()
        self.addCleanup(swap.stop)

    def test_paths_survive_relocation_and_spaces(self):
        worker = gen.render()
        links = re.findall(r'^#\[path = (".*")\]$', worker, re.MULTILINE)
        modules = [Path(json.loads(link)) for link in links]
        self.assertEqual(len(modules), 5)
        self.assertEqual(
            set(modules),
            {
                self.checkout / rel
                for rel in (
                    gen.BOARD / "board.rs",
                    gen.BOARD / "bitboard.rs",
                    gen.RESIDENT / "trace.rs",
                    gen.KERNEL,
                    gen.BRIDGE,
                )
            },
        )
        self.assertTrue(all(p.is_absolute() and p.is_file() for p in modules))
        self.assertNotIn("include!(", worker)
        self.assertIn("mod tests {", worker)
        self.assertIn("fn synthetic_cpu_tree_checks_full_readout()", worker)
        self.assertEqual(worker, gen.render())

    def test_exact_source_bytes(self):
        for rel in gen.FROZEN:
            with self.subTest(path=rel):
                path = self.checkout / rel
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "changed frozen"):
                    gen.render()
                path.write_bytes(original)

    def test_missing_or_redirected_module(self):
        path = self.checkout / gen.BRIDGE
        elsewhere = self.temp / "same.rs"
        path.rename(elsewhere)
        with self.assertRaisesRegex(ValueError, "missing or redirected"):
            gen.render()
        path.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "missing or redirected"):
            gen.render()

    def test_edits_require_a_unique_anchor(self):
        for source in ("z", "xyzxyz"):
            with self.assertRaisesRegex(ValueError, "expected one match"):
                gen._edit(source, "xy", "new")
        self.assertEqual(gen._edit("xyz", "xy", "new"), "newz")
        sources = gen._read()
        sources[gen.RESIDENT / "worker.rs"] += "mod trace;\n"
        with (
            patch.object(gen, "_read", return_value=sources),
            self.assertRaisesRegex(ValueError, "found 2"),
        ):
            gen.render()

    def test_output_is_exclusive_and_separate(self):
        work = self.temp / "build with spaces"
        path = gen.write(work)
        self.assertEqual(path, work / "worker.rs")
        self.assertEqual(path.read_bytes(), gen.render().encode())
        path.write_text("preserve previous run")
        with self.assertRaises(FileExistsError):
            gen.write(work)
        self.assertEqual(path.read_text(), "preserve previous run")
        with self.assertRaisesRegex(ValueError, "separate"):
            gen.write(self.checkout / gen.RESIDENT)

    def test_panel_and_timers(self):
        worker = gen.render()
        for line in (
            "const DEV: usize = 128;",
            "req.start > DEV - req.n",
            "b.passes != 0",
            "4 | 8 | 14",
            gen.MODES,
            "let first = initial(net, boards)?;",
            "graph.capture()?;",
            "bridge::HostUpload::warm(&mut eager, n)?",
            "bridge::HostUpload::warm(&mut graph, n)?",
            "work.finish_host(n, config.budget, predict)?;",
            "let mut trace = bridge::trace(req)?;",
        ):
            self.assertEqual(worker.count(line), 1, line)
        self.assertNotIn("eager.capture(", worker)
        self.assertLess(
            worker.index("graph.capture()"), worker.index("HostUpload::warm")
        )
        self.assertIn("if bridge::on_host(req.mode)", worker)
        self.assertIn("bridge::predict(req.mode, net, plan, x)", worker)


if __name__ == "__main__":
    unittest.main()
