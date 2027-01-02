# usage: python3 -BS test_minimum.py
"""Exercise the allocation and analysis without any recorded panels."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from check import Paired, prefix_row
from outcomes import BANDS, CAPS, FIXED, decision, ok, select, upper
from runner import assemble, main


class Minimum(unittest.TestCase):
    def test_crossing_probe_and_unused_depth(self):
        # Two 18-step skill probes cross 24. Two simulations use 42 calls. Charge the remaining 18.
        ledger = "2:36:2:42:18:3:54:0:1:1:23:1:6:0:0:1:3:hh"
        self.assertEqual(prefix_row(ledger, 3, 0, 96, "p")[1], (1, 2, 36, 0, 0))
        for text in (
            ledger[:-1],
            ledger + "0",
            ledger.replace(":18:", ":17:"),
            ledger.replace("hh", "xx"),
        ):
            with self.assertRaises(ValueError):
                prefix_row(text, 3, 0, 96, "g")
        with self.assertRaises(ValueError):
            prefix_row(ledger, 3, 0, 96, "u")

    def test_ineligible_root_and_maximum_share(self):
        fixed = "72:72:1:24:0:0:0:0:1:73:23:0:0:0:0:0:0:"
        self.assertEqual(prefix_row(fixed, 0, 0, 96, "max")[1], (0,) * 5)
        with self.assertRaises(ValueError):
            prefix_row(fixed, 0, 0, 96, "p")
        with self.assertRaises(ValueError):
            prefix_row(fixed, 1, 25, 96, "g")

    def test_risk_selection_checks_all_six_rules(self):
        study = Paired()
        for band in (1, 3):
            for cap in CAPS:
                for panel in ("development", "validation"):
                    data = study.data[panel, band, cap]
                    for mode in FIXED:
                        data[mode].append((-12, 1, 0.1, 0, 1, 0))
                    data["p"] = [(-12.5, 1, 0.03, 0, 1, 0)]
                    data["max"] = [(-12, 0.9, 0, 0, 1, 0)]
        refs, choices = select(study.data)
        self.assertEqual(set(refs.values()), {("0", "p")})
        self.assertEqual(len(choices.splitlines()), 25)

    def test_one_sided_guards(self):
        self.assertAlmostEqual(upper(0, 768), 1 - 0.05 ** (1 / 768))
        self.assertLess(upper(2, 768), 0.01)
        self.assertGreater(upper(4, 768), 0.01)
        self.assertFalse(ok((-0.001, 0, 0, 0, 0), True))
        self.assertTrue(ok((-0.002, 0, 0, 0, 0), True))
        self.assertFalse(ok((-0.002, 0, 0, 1, 0), True))
        self.assertTrue(ok((0.004, 0, 0, 0, 0), False))
        self.assertFalse(ok((0.005, 0, 0, 0, 0), False))

    def test_duplicate_references_and_insufficient_evidence(self):
        cells = "band\tcap\tmode\tgate\n" + "".join(
            f"{band}\t{cap}\t{mode}\t1\n"
            for band in BANDS
            for cap in CAPS
            for mode in ("p", "u", "u")
        )
        self.assertEqual(decision(cells).splitlines()[-1], "all\tall\t16\t16\t0\t0\t1")
        insufficient = cells.replace("p\t1", "p\tNA", 1)
        self.assertEqual(
            decision(insufficient).splitlines()[-1], "all\tall\t16\t15\t0\t1\t0"
        )
        with self.assertRaises(ValueError):
            decision(cells.replace("u\t1", "u\tNA", 1))

    def test_instrumentation_uses_only_a_scratch_copy(self):
        with TemporaryDirectory() as tmp:
            path = assemble(Path(tmp))
            self.assertIn("floor::trace", path.read_text())
            self.assertIn("Mode::Prefix", (Path(tmp) / "search.rs").read_text())

    def test_missing_records_fail(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            Paired().load(Path(tmp), {"development": 999}, None, None)

    def test_replay_cannot_open_blind_without_rechecking_selection(self):
        for phase in ("blind", "repeat"):
            with (
                TemporaryDirectory() as tmp,
                patch("sys.argv", ["runner.py", "--records", tmp, "--phase", phase]),
                patch("runner.HERE", Path(tmp)),
                patch("runner.keys", side_effect=lambda _, stage: {stage: 1}),
                patch("runner.build", return_value="collector"),
                patch("runner.collect") as collect,
                patch("subprocess.check_output", return_value=b"changed"),
            ):
                (Path(tmp) / "selection.tsv").write_bytes(b"sealed")
                with self.assertRaisesRegex(ValueError, "frozen choices"):
                    main()
                self.assertEqual(collect.call_count, int(phase == "repeat"))


if __name__ == "__main__":
    unittest.main()
