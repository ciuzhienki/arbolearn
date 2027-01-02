"""Exercise packed layout gates on historical records without running a worker."""

import json
import lzma
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controls import review as shared
from controls.columns import review as columns

A, B = columns.RUNS


class Layouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def panels(file, plan):
            return shared.restore(
                lzma.decompress((shared.HERE / file).read_bytes()), plan
            )

        cls.base = panels("binding.jsonl.xz", shared.BINDING)["ml9 width"]
        cls.failure = next(
            t
            for t in panels("variants.jsonl.xz", shared.CONTROLS)["provider"]["trials"]
            if not t["trajectory_match"]
        )
        cls.digest = cls.base["execution"]["program_sha256"]

    def panel(self, name=A):
        # Relabel known records in memory to exercise the new schedule only.
        report = deepcopy(self.base)
        widths, packed = columns.RUNS[name]
        report["rolling"] = dict(zip(shared.SIDES, widths, strict=True))
        report["execution"]["packed_columns"] = dict(
            zip(shared.SIDES, packed, strict=True)
        )
        rows = {(t["case"], t["spec"]["seed"] - 461): t for t in report["trials"]}
        report["trials"] = []
        for case, seed, order in shared.schedule(columns.START):
            t = rows[case, seed - columns.START]
            t["spec"]["seed"] = seed
            t["order"] = order
            for side, flag in zip(shared.SIDES, packed, strict=True):
                t["build"][side].update(packed_columns=flag, cpu_plan=False)
            report["trials"].append(t)
        return report

    def test_clock_audit_and_historical_constraint(self):
        panel = self.panel()
        first = panel["trials"][0]
        first["sm_mhz"]["rust"] = [1350, None]
        with self.assertRaisesRegex(ValueError, "clock"):
            shared.check_trial(first)
        reports = {A: panel}
        columns.check(reports, {A: 0}, self.digest)
        text = "\n".join(columns.tables(reports))
        self.assertIn("1350 to 1755", text)
        self.assertIn("missing × 1", text)
        self.assertNotIn("withheld", text)

    def test_reject_wrong_run_or_trajectory(self):
        for change in (
            lambda p, t: p["trials"].pop(),
            lambda p, t: p["rolling"].update(reference=32),
            lambda p, t: p["execution"]["packed_columns"].update(rust=1),
            lambda p, t: p["execution"].update(reference_sha256="9" * 64),
            lambda p, t: t["spec"].update(seed=461),
            lambda p, t: t["order"].reverse(),
            lambda p, t: t["build"]["rust"].update(packed_columns=False),
            lambda p, t: t["build"]["reference"].pop("packed_columns"),
            lambda p, t: t["build"]["rust"].update(cpu_plan=True),
            lambda p, t: t["times_ns"]["rust"].pop(),
            lambda p, t: t["sm_mhz"].update(reference=[1755, -1]),
            lambda p, t: t["checks"]["129"]["rust"]["losses"].pop(),
            lambda p, t: t["checks"]["1"]["rust"]["losses"].__setitem__(0, 0.0),
            lambda p, t: t.update(trajectory_match=False),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                p = self.panel()
                change(p, p["trials"][0])
                with self.assertRaises(ValueError):
                    columns.check({A: p}, {A: 0}, self.digest)

    def test_shared_layout_matches_in_opposite_slots(self):
        reports = {A: self.panel(), B: self.panel(B)}
        exits = {A: 0, B: 0}
        columns.check(reports, exits, self.digest)
        reports[B]["execution"]["affinity"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "configuration"):
            columns.check(reports, exits, self.digest)
        reports[B] = self.panel(B)
        reports[B]["trials"][0]["reference_loss"] += 1e-10
        with self.assertRaisesRegex(ValueError, "packed results"):
            columns.check(reports, exits, self.digest)

    def test_verified_failure_withholds_exactly_one_case(self):
        panel = self.panel()
        trial = next(
            t for t in panel["trials"] if t["fixture"] == self.failure["fixture"]
        )
        trial.update(checks=self.failure["checks"], trajectory_match=False)
        reports = {A: panel}
        with self.assertRaisesRegex(ValueError, "exit code"):
            columns.check(reports, {A: 0}, self.digest)
        columns.check(reports, {A: 1}, self.digest)
        text = "\n".join(columns.tables(reports))
        self.assertEqual(text.count("withheld"), 2)
        self.assertEqual(text.count("| mse-wide | withheld |"), 2)
        self.assertIn("| 129 | params |", text)
        self.assertIn("| 129 | scores |", text)

    def test_short_failure_does_not_pool_the_two_comparisons(self):
        reports = {A: self.panel(), B: self.panel(B)}
        trial = next(t for t in reports[A]["trials"] if t["case"] == "mse-wide")
        check = trial["checks"]["33"]
        check["gap"]["params"] = deepcopy(
            self.failure["checks"]["129"]["gap"]["params"]
        )
        check["close"] = trial["matched"] = False
        columns.check(reports, {A: 1, B: 0}, self.digest)
        text = "\n".join(columns.tables(reports))
        self.assertIn("| 33 | params |", text)
        self.assertIn(f"| {A} | mse-wide | withheld |", text)
        self.assertNotIn(f"| {B} | mse-wide | withheld |", text)
        check["gap"]["params"]["first"]["index"] = -1
        with self.assertRaisesRegex(ValueError, "mismatch index"):
            columns.check(reports, {A: 1, B: 0}, self.digest)

    def test_manifest_and_original_bytes(self):
        root = Path("synthetic")
        files = {
            root / "versions.txt": b"release\n",
            root / "worker.sha256": "".join(
                f"{self.digest}  bin/{k}\n"
                for k in ("supervised", "panel.py", "variants.py")
            ).encode(),
            root / f"{A}.json": (json.dumps(self.panel()) + "\n").encode(),
            root / f"{A}.exit": b"0\n",
        }
        files[columns.HERE / "protocol.md"] = (
            columns.HERE / "protocol.md"
        ).read_bytes()
        with patch.object(
            Path, "read_bytes", side_effect=files.__getitem__, autospec=True
        ):
            data = columns.source(root)
        self.assertNotIn(b"bin/", data)
        self.assertEqual(list(columns.restore(data, b"release\n")), [A])
        with self.assertRaisesRegex(ValueError, "package list"):
            columns.restore(data, b"other")
        with self.assertRaisesRegex(ValueError, "report bytes"):
            columns.restore(data.replace(b"ce-odd", b"ce-new"), b"release\n")


if __name__ == "__main__":
    unittest.main()
