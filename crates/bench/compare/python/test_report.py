"""Check the paired study on synthetic inputs or the restored archive."""
# usage: python3 -BS crates/bench/compare/python/test_report.py [--archive] [test options]

import argparse
import json
import sys
import unittest
from collections import Counter
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import public_copy
import report
import reproduce
import snapshot
import trials
from fixtures import study as study_fixture


class StudyTests(unittest.TestCase):
    archive = False

    @classmethod
    def setUpClass(cls):
        if cls.archive:
            cls.data = report.DATA
            required = (*public_copy.FILES, "provenance.json")
            missing = [name for name in required if not (cls.data / name).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Restore {', '.join(missing)} in {cls.data} for --archive"
                )
        else:
            directory = Path(cls.enterClassContext(TemporaryDirectory()))
            cls.data = study_fixture.publish(directory)

    def test_public_copies_have_distinct_hashes_from_original_inputs(self):
        current = public_copy.hashes(self.data)
        if self.archive:
            proof = json.loads((self.data / "provenance.json").read_bytes())
            original = proof["original_sha256"]
            self.assertEqual(set(original), set(current))
            self.assertEqual(proof["public_sha256"], current)
        else:
            # The synthetic study starts with inputs only. Publication creates its report.
            original = {
                name: trials.sha(self.data.parent / name)
                for name in current
                if name != "study.json"
            }
        same = {name for name, digest in original.items() if current[name] == digest}
        self.assertEqual(same, {"audit.json", "l4.json"})

    def test_exact_fields_in_the_published_documents(self):
        for name in ("strength.json", "policies.json", "build.json", "audit.json"):
            data = json.loads((self.data / name).read_bytes())
            report.check_fields(name, data)
            for change in ("extra", "missing"):
                bad = data.copy()
                if change == "extra":
                    bad["cpus"] = [0]
                else:
                    del bad["schema"]
                with (
                    self.subTest(name=name, change=change),
                    self.assertRaisesRegex(ValueError, "unexpected fields"),
                ):
                    report.check_fields(name, bad)

    def test_wrong_arm_binary_stops_before_output_or_local_measurement(self):
        arm = json.loads((self.data / "arm64.json").read_bytes())
        hashes = {key: arm[key] for key in ("binary", "wide_binary")}
        args = ["reproduce.py", "local", "unused", "--arm-data", str(self.data)]
        for key in hashes:
            with (
                self.subTest(key=key),
                patch.object(reproduce.sys, "argv", args),
                patch.object(reproduce.platform, "machine", return_value="x86_64"),
                patch.object(Path, "is_file", return_value=True),
                patch.object(Path, "mkdir", side_effect=AssertionError),
                patch.object(Path, "write_bytes", side_effect=AssertionError),
                patch.object(
                    snapshot, "executables", return_value={**hashes, key: "changed"}
                ),
                patch.object(reproduce, "record", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, f"arm64 {key} mismatch"),
            ):
                reproduce.main()

    def test_input_changes_prevent_manifest_generation(self):
        arm = json.loads((self.data / "arm64.json").read_bytes())
        hashes = {key: arm[key] for key in ("binary", "wide_binary")}
        with (
            patch.object(snapshot, "executables", return_value=hashes),
            patch.object(snapshot, "source_hash", return_value="source"),
            patch.object(trials, "sha", return_value="binary"),
            patch.object(
                snapshot.subprocess, "check_output", side_effect=AssertionError
            ),
        ):
            initial = snapshot.inputs(arm)
            for key in ("source_sha256", "lock_sha256", "arm64", "x86-64", "sampled"):
                before = {**initial, key: "changed"}
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(
                        ValueError, f"{key} changed during collection"
                    ),
                ):
                    snapshot.manifest(self.data, None, [], "", before)

    def test_fresh_collection_retains_runs_and_only_reports_pressure_changes(self):
        fixture = self.data / "arm64.json"
        data = json.loads(fixture.read_bytes())
        before = dict.fromkeys(trials.EVENTS, 8)
        after = dict(before, high=11)
        strings = [json.dumps(row) for b in data["blocks"] for row in b["runs"]]
        with (
            patch.object(trials, "wide_rows", return_value=data["wide"]),
            patch.object(trials, "counters", side_effect=[before, after]),
            patch.object(trials.platform, "release", return_value="6.1.2-private"),
            patch.object(trials.subprocess, "check_output", side_effect=strings),
        ):
            collected = trials.run(
                fixture, fixture, data["workers"], data["games"], data["budget"]
            )
        self.assertEqual(collected["blocks"], data["blocks"])
        self.assertEqual(collected["kernel"], "6.1.2")
        self.assertEqual(
            collected["pressure"], dict(dict.fromkeys(trials.EVENTS, 0), high=3)
        )
        self.assertEqual(
            report.timing(collected)["estimates"], report.timing(data)["estimates"]
        )
        self.assertIsNone(trials.pressure({}, {}))
        self.assertIsNone(trials.pressure(after, before))

    def test_missing_or_unreadable_cgroups_do_not_prevent_collection(self):
        for error in (FileNotFoundError, PermissionError, ValueError):
            with (
                self.subTest(error=error),
                patch.object(trials.Path, "read_text", side_effect=error),
            ):
                self.assertEqual(trials.counters(), {})

    def test_host_rejects_private_metadata_and_invalid_pressure(self):
        data = json.loads((self.data / "arm64.json").read_bytes())
        for field, value in (
            ("cpus", [0]),
            ("kernel", "6.1.2-private"),
            ("pressure", {"high": 2}),
            ("pressure", dict(data["pressure"], high=-1)),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.timing({**data, field: value})
        row = data["blocks"][0]["runs"][0]
        row["started"] = 0
        with self.assertRaisesRegex(ValueError, "unexpected trial metadata"):
            report.timing(data)
        del row["started"]
        data["blocks"][0]["before"] = {}
        with self.assertRaisesRegex(ValueError, "unexpected block metadata"):
            report.timing(data)

    def test_changed_observations_fail_the_manifest_check(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in (*report.RAW, "build.json"):
                (directory / name).write_bytes((self.data / name).read_bytes())
            with (directory / "arm64.json").open("ab") as output:
                output.write(b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch for arm64.json"):
                report.report(directory)

    def test_every_slot_and_ordered_pair_is_balanced(self):
        orders = list(trials.schedule())
        self.assertEqual(len(orders), 16)
        for slot in zip(*orders, strict=True):
            self.assertEqual(Counter(slot), dict.fromkeys(trials.CONFIGS, 2))
        pairs = Counter(pair for order in orders for pair in pairwise(order))
        self.assertEqual(len(pairs), 8 * 7)
        self.assertEqual(set(pairs.values()), {2})

    def test_report_recomputes_from_recorded_observations(self):
        data = report.report(self.data)
        self.assertEqual(data, json.loads((self.data / "study.json").read_text()))
        if self.archive:
            self.check_published_tables(data)
        else:
            strength = data["strength"]
            self.assertEqual(
                (strength["positions"], strength["audited"], strength["actions"]),
                (2, 1, 3),
            )
            hits = [r["hits"] for r in strength["scores"] if r["name"] == "mcts"]
            self.assertEqual(hits, [2, 0, 2])
            self.assertEqual(
                [r["mean"] for r in data["policies"]["samples"]], [0.5] * 12
            )
        for budget in (64, 256, 1024):
            scores = [r for r in data["strength"]["scores"] if r["budget"] == budget]
            ref = next(r["hits"] for r in scores if r["name"] == "open_spiel")
            for r in scores:
                self.assertEqual(r["hits"] - ref, r["plus"] - r["minus"])

    def check_published_tables(self, data):
        """Check the compact tables against the observations, including row labels."""
        notes = (report.ROOT / "docs/paired-benchmarks.md").read_text().splitlines()

        def check_table(header, rows):
            start = notes.index(header) + 2
            self.assertEqual(notes[start : start + len(rows)], rows)

        labels = {
            "mcts": "Halving and tracking",
            "mcts-puct": "PUCT",
            "mcts-uct": "UCT",
            "mcts-zxqfl": "`zxqfl` 0.3.0",
            "mctrust": "`mctrust` 0.4.3",
            "mcts+reuse": "Halving with reuse",
            "mcts-puct+reuse": "PUCT with reuse",
            "mcts-uct+reuse": "UCT with reuse",
            "open_spiel": "OpenSpiel",
        }
        arm, x86 = (host["estimates"] for host in data["hosts"])
        timings = []
        for a, b in zip(arm, x86, strict=True):
            self.assertEqual(a["name"], b["name"])
            timings.append(
                f"| {labels[a['name']]} | {a['rate'][0]:.2f} | {b['rate'][0]:.2f} "
                f"| {a['paired'][0]:.3f} | {b['paired'][0]:.3f} |"
            )
        check_table(
            "| Configuration | ARM Games per Second | X86 Games per Second "
            "| ARM Paired Ratio | X86 Paired Ratio |",
            timings,
        )
        hits = {(r["name"], r["budget"]): r["hits"] for r in data["strength"]["scores"]}
        endgames = []
        for name in report.PLAYERS:
            counts = " | ".join(f"{hits[name, budget]:,}" for budget in (64, 256, 1024))
            endgames.append(f"| {labels[name]} | {counts} |")
        check_table(
            "| Configuration | 64 Visits | 256 Visits | 1,024 Visits |", endgames
        )

    def test_exact_discordances_and_step_down_multiplicity(self):
        self.assertEqual(report.exact_p(0, 0), 1)
        self.assertEqual(report.exact_p(3, 3), 1)
        self.assertEqual(report.exact_p(1, 7), 18 / 256)
        self.assertEqual(report.exact_p(7, 1), 18 / 256)
        rows = [{"name": "mcts", "p": p} for p in (0.04, 0.01, 0.012)]
        rows.append({"name": "open_spiel", "p": None})
        report.holm(rows)
        self.assertEqual([row.get("holm") for row in rows], [0.04, 0.03, 0.03, None])

    def test_audit_rejects_even_one_wrong_action_value(self):
        data = json.loads((self.data / "strength.json").read_text())
        audit = json.loads((self.data / "audit.json").read_text())
        self.assertEqual(
            report.audit_labels(data, audit)["audited"], len(audit["values"])
        )
        audit["values"][0][0][1] += 1
        with self.assertRaisesRegex(ValueError, "oracle disagreement"):
            report.audit_labels(data, audit)

    def test_rate_ratios_are_paired_before_taking_medians(self):
        data = json.loads((self.data / "arm64.json").read_text())
        for i, block in enumerate(data["blocks"]):
            for r in block["runs"]:
                rate = 10.0
                if r["library"] == report.BASE:
                    rate = (2, 6, 10, 10)[i % 4]
                elif r["library"] == "mcts" and not r["reuse"]:
                    rate = (4, 12, 10, 20)[i % 4]
                r["seconds"] = data["games"] / rate
                r["games_per_second"] = rate
                r["decisions_per_second"] = r["decisions"] / r["seconds"]
        row = report.timing(data)["estimates"][0]
        self.assertEqual(row["rate"], [11, 4, 20])
        self.assertEqual(row["paired"], [2, 1, 2])
        self.assertNotEqual(row["paired"][0], 11 / 8)

    def test_incomplete_mixed_or_inconsistent_blocks_are_rejected(self):
        for field, value in (
            ("seed", 0),
            ("budget", 1),
            ("seconds", 0.1),
            ("p95_ms", 0),
        ):
            data = json.loads((self.data / "arm64.json").read_text())
            data["blocks"][0]["runs"][0][field] = value
            with self.assertRaises(ValueError):
                report.timing(data)
        data["blocks"].pop(0)
        with self.assertRaises(ValueError):
            report.timing(data)

    def test_comparison_detects_ties_and_separates_changed_optimality(self):
        left = json.loads((self.data / "strength.json").read_text())
        left["rows"] = left["rows"][:2]
        right = deepcopy(left)
        for row in right["rows"]:
            del row["choices"]["open_spiel"]
        clean = report.compare_moves(left, right)
        self.assertEqual((clean["decisions"], clean["changed"]), (30, 0))
        self.assertEqual(clean["changes"], [])
        scores = dict(left["rows"][0]["position"]["values"])
        best = [m for m, value in scores.items() if value == max(scores.values())]
        other = next(m for m in scores if m not in best)
        left["rows"][0]["choices"]["mcts"] = [best[0], other, best[0]]
        right["rows"][0]["choices"]["mcts"] = [best[1], best[1], other]
        result = report.compare_moves(left, right)
        self.assertEqual(result["changed"], 3)
        self.assertEqual(
            [(d["budget"], d["gained"], d["lost"]) for d in result["changes"]],
            [(64, 0, 0), (256, 1, 0), (1024, 0, 1)],
        )
        self.assertEqual(result["changes"][0]["first_seed"], left["seed"])

    def test_position_seed_wraps_like_the_rust_panel(self):
        data = json.loads((self.data / "strength.json").read_text())
        data["rows"] = data["rows"][:2]
        data["seed"] = data["rows"][0]["seed"] = (1 << 64) - 1
        data["rows"][1]["seed"] = 0
        self.assertEqual(report.compare_moves(data, data)["changed"], 0)
        for seed in (-1, 1 << 64, False, 0.0):
            data["seed"] = data["rows"][0]["seed"] = seed
            data["rows"][1]["seed"] = seed + 1
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                report.grade(data)

    def test_matched_but_corrupted_histories_and_moves_are_rejected(self):
        data = json.loads((self.data / "strength.json").read_text())
        data["rows"] = data["rows"][:1]
        for case in (
            "opening",
            "pass",
            "square",
            "empties",
            "missing",
            "extra",
            "wdl",
            "move",
        ):
            bad = deepcopy(data)
            row = bad["rows"][0]
            p = row["position"]
            if case == "opening":
                p["moves"][0] = 0
            elif case == "pass":
                p["moves"].insert(0, 64)
            elif case == "square":
                p["moves"][1] = p["moves"][0]
            elif case == "empties":
                bad["empties"] += 1
            elif case == "missing":
                p["values"] = [v for v in p["values"] if v[0] != 48]
            elif case == "extra":
                p["values"].append([27, 0])
            elif case == "wdl":
                p["values"][0][1] = True
            else:
                row["choices"]["mcts"][0] = True
            with self.subTest(case=case), self.assertRaises(ValueError):
                report.compare_moves(bad, bad)

    def test_comparison_rejects_different_histories_labels_or_rules(self):
        left = json.loads((self.data / "strength.json").read_text())
        left["rows"] = left["rows"][:2]
        for case in (
            "seed",
            "position",
            "label",
            "empty",
            "player",
            "set",
            "length",
            "move",
        ):
            right = deepcopy(left)
            row = right["rows"][0]
            if case == "seed":
                right["seed"] += 1
            elif case == "position":
                row["position"]["moves"].pop()
            elif case == "label":
                row["position"]["values"][0][1] = -1
            elif case == "empty":
                right["rows"].clear()
            elif case == "player":
                del row["choices"]["mcts"]
            elif case == "set":
                del row["choices"]["open_spiel"]
            elif case == "length":
                right["rows"].pop()
            else:
                row["choices"]["mcts"][0] = -1
            with self.subTest(case=case), self.assertRaises(ValueError):
                report.compare_moves(left, right)

    def test_paired_positions_reject_missing_illegal_and_repeated_records(self):
        data = json.loads((self.data / "strength.json").read_text())
        data["rows"] = data["rows"][:1]
        row = data["rows"][0]
        report.grade(data)
        data["rows"].append(row)
        with self.assertRaisesRegex(ValueError, "position seed"):
            report.grade(data)
        data["rows"][1] = {**row, "seed": row["seed"] + 1}
        with self.assertRaisesRegex(ValueError, "repeated history"):
            report.grade(data)
        data["rows"].pop()
        row["choices"]["mcts"][0] = -1
        with self.assertRaises(ValueError):
            report.grade(data)
        del row["choices"]["mcts"]
        with self.assertRaises(ValueError):
            report.grade(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="require the published files and provenance in crates/bench/compare/data",
    )
    args, remaining = parser.parse_known_args()
    StudyTests.archive = args.archive
    unittest.main(argv=[sys.argv[0], *remaining])
