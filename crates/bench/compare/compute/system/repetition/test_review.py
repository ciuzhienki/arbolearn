"""Run offline checks with generated timing rows and one unregistered sampler seed."""

import hashlib
import itertools
import json
import shutil
import sys
import unittest
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import panel
import review
import runner
from panel import (
    ARMS,
    BATCHES,
    REFRESHES,
    STEPS,
    check_rows,
    order,
    payload,
    sampler,
)
from replay import replay


def fake(batch, i, seed):
    live, identity, abandon = panel.sampler(seed)[batch]
    times = []
    for arm in order(ARMS, i + i // 4 + BATCHES.index(batch)):
        indexed = arm in ("cache", "fresh")
        active = indexed and batch > 10
        count = REFRESHES if arm == "cache" else STEPS
        times.append(
            {
                "arm": arm,
                "built": 100,
                "prepared": 200,
                "advanced": 300,
                "exported": 400,
                "elapsed": (1_000_000 if active else 2_000_000),
                "refreshes": count if active else 0,
                "catalog": 11 if active else 0,
                "payload": payload("lake", STEPS, live) - 8 * (44 - batch) * STEPS
                if active
                else 0,
                "fallback": indexed and not active,
                "greedy": [0] * 11,
                "state": "b" * 64,
                "losses": "c" * 64,
            }
        )
    return {
        "batch": batch,
        "seed": seed,
        "trial": i,
        "steps": STEPS,
        "live": live,
        "replay": identity,
        "abandon_at": abandon,
        "process": {"pid": i + 1, "warmup": 3157, "tick_ns": 9, "median_tick_ns": 10},
        "generation": 1,
        "common": 2,
        "check": 3,
        "timings": times,
    }


def block(i):
    return [fake(n, i, 3157) for n in order(BATCHES, i)]


class Repetition(unittest.TestCase):
    def test_sampler_and_capacity(self):
        self.assertEqual(
            {k: v[0] for k, v in sampler(3157, 36).items()},
            {10: 277, 11: 307, 22: 618, 44: 1239},
        )
        self.assertEqual(
            sampler(3157, 36)[10],
            (
                277,
                "b9ae0b35a0e47e109f4b29000d4334f429a7bcca0ca134cc581cf4f425baf098",
                25,
            ),
        )
        self.assertEqual(sampler(3157)[44][0], replay("lake", 3157)[384][0])
        rows = block(0)
        check_rows(rows, [3157], 3157)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_rows(rows[:-1], [3157], 3157)
        for item, key, value in (
            (0, "fallback", False),
            (1, "refreshes", 0),
            (1, "payload", 1),
            (1, "catalog", 10),
            (1, "elapsed", 111),
            (1, "greedy", [1] * 11),
            (1, "losses", "f" * 64),
            (1, "state", "e" * 64),
        ):
            bad = deepcopy(rows)
            for timing in bad[item]["timings"]:
                if timing["arm"] == "cache":
                    timing[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_rows(bad, [3157], 3157)
        for key, value in (("replay", "0" * 64), ("abandon_at", 27)):
            bad = deepcopy(rows)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                check_rows(bad, [3157], 3157)
        for path in rows[0]["timings"]:
            path["exported"] = path["elapsed"]
        check_rows(rows, [3157], 3157)
        rows[0]["live"] += 1
        with self.assertRaisesRegex(ValueError, "successor"):
            check_rows(rows, [3157], 3157)

    def test_design_balances_positions_and_predecessors(self):
        data = [block(i) for i in range(16)]
        for batch in BATCHES:
            order_pairs = Counter()
            predecessors = Counter()
            for rows in data:
                selected = next(r for r in rows if r["batch"] == batch)
                names = [t["arm"] for t in selected["timings"]]
                order_pairs[rows.index(selected), names[0]] += 1
                predecessors.update(itertools.pairwise(names))
            self.assertEqual(len(order_pairs), 16)
            self.assertEqual(len(predecessors), 12)
            self.assertEqual(set(predecessors.values()), {4})

    def test_clock_guard_and_work_accounting(self):
        records = {p: [r for i in range(16) for r in block(i)] for p in ("a", "b")}
        rows, costs = review.tables(records, 1)
        self.assertEqual(len(rows), 14)
        self.assertEqual(len(costs), 16)
        self.assertEqual(rows[0]["decision"], "inside")
        self.assertEqual(rows[2]["decision"], "faster")
        broken, _ = review.tables(records, 101)
        self.assertEqual({r["decision"] for r in broken if r["batch"] != 10}, {"noise"})
        live = sampler(3157)[11][0]
        for arm in costs:
            if arm["batch"] != 11:
                continue
            expected = 127 * (17 * 11 * STEPS + 40 * live)
            if arm["arm"] in ("cache", "fresh"):
                expected = 127 * 220 * (STEPS + arm["refreshes"])
            self.assertEqual(arm["multiplies"], expected)

    def test_control_order_drift(self):
        records = {p: [r for i in range(16) for r in block(i)] for p in ("a", "b")}
        for panel_rows in records.values():
            for row in panel_rows:
                if row["batch"] == 11:
                    paths = [
                        t for t in row["timings"] if t["arm"] in ("cursor", "repeat")
                    ]
                    paths[0]["elapsed"] = 2_080_000
        rows, _ = review.tables(records, 1)
        selected = [r for r in rows if r["batch"] == 11]
        self.assertEqual({r["decision"] for r in selected}, {"noise"})
        self.assertTrue(all(r["control_order_ratio"] > review.MARGIN for r in selected))

    def test_ratio_first_and_strict_limits(self):
        times = [(100, 100), (10, 40), (40, 20), (1, 1)] * 8
        rows = []
        for i, (x, y) in enumerate(times):
            current = [{"arm": "a", "elapsed": x}, {"arm": "b", "elapsed": y}]
            rows.append({"timings": current if i % 2 else current[::-1]})
        summary = review.ratio(rows, "a", "b")
        self.assertEqual(summary["ratio"], 1)
        self.assertEqual(review.result(summary), "unresolved")
        self.assertLess(review.bound(8), Fraction(1, 20))
        self.assertGreater(review.bound(9), Fraction(1, 20))
        self.assertEqual(
            review.result({"low": 1, "high": review.MARGIN, "a": 1, "b": 1}), "inside"
        )
        self.assertEqual(
            review.result({"low": 2, "high": 2, "a": 2, "b": 1}), "unresolved"
        )
        self.assertEqual(
            review.result({"low": 2, "high": 2, "a": 2, "b": 2}, False), "noise"
        )

    def test_archive_and_order(self):
        snapshot = sampler(3157)
        idle = {"load": [0.0, 0.0, 0.0], "pressure_10s": 0.0}
        host = {
            "arch": "aarch64",
            "bits": 64,
            "cpu": "mock",
            "threads": 1,
            "affinity": [0],
            "clock_ns": 1,
            "governor": "fixed",
        }
        seeds = list(range(10**7, 10**7 + 38))

        def launch(_cmd, _env, _work, seed, warmup, i):
            rows = [fake(n, i, seed) for n in order(BATCHES, i)]
            for row in rows:
                row["process"].update(pid=seed, warmup=warmup)
            return rows, {
                "pid": seed,
                "before": idle,
                "after": idle,
                "elapsed_ns": 40_000_000,
            }

        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            local = parent / "repetition"
            local.mkdir()
            args = SimpleNamespace(
                cpu=0, seeds=local / "seeds.txt", records=parent / "records", panel="b"
            )
            args.seeds.write_text("".join(f"{i}\n" for i in seeds))
            commitment = review.digest(args.seeds)
            (local / "seeds.sha256").write_text(f"{commitment}  seeds.txt\n")
            (local / "system-runner").write_bytes(b"test")
            cfg = {
                "binary": review.digest(local / "system-runner"),
                "seeds": commitment,
                "flags": review.FLAGS,
                "source": (review.HERE.parent / "build.sha256").read_text().split()[0],
                "profile": "release",
                "arch": "aarch64",
                "opt_level": 3,
                "compiler_overrides": False,
                "incremental": False,
                "home_paths_removed": True,
                "cargo_config": "empty",
                "compiler_trace": "d" * 64,
                **dict.fromkeys(("rustc", "cargo", "cross", "zig"), "test"),
            }
            shutil.copyfile(
                review.HERE.parent / "build.sha256", parent / "build.sha256"
            )
            lines = [
                f"{review.digest(local / 'seeds.sha256')}  repetition/seeds.sha256\n"
            ]
            for field, name in (
                ("runner", "repetition/runner.py"),
                ("validator", "repetition/panel.py"),
                ("collector", "collect.py"),
                ("sampler", "replay.py"),
            ):
                dest = parent / name
                shutil.copyfile(review.HERE.parent / name, dest)
                if dest.parent == parent:
                    shutil.copyfile(dest, local / dest.name)
                cfg[field] = review.digest(dest)
                lines.append(f"{cfg[field]}  {name}\n")
            (local / "study.sha256").write_text("".join(lines))
            cfg["study"] = review.digest(local / "study.sha256")
            (local / "build.json").write_text(json.dumps(cfg))
            clock = itertools.count(0, 1_000_000_000)
            with (
                patch.object(runner, "HERE", local),
                patch.object(review, "HERE", local),
                patch.object(runner, "load", return_value=idle),
                patch.object(runner, "pin", return_value=host),
                patch.object(
                    runner.time, "perf_counter_ns", side_effect=lambda: next(clock)
                ),
                patch.object(panel, "sampler", return_value=snapshot),
                patch.object(runner, "launch", side_effect=launch),
                patch("builtins.print"),
            ):
                with self.assertRaisesRegex(ValueError, "sequence"):
                    runner.collect(args)
                args.panel = "develop"
                with (
                    patch.object(
                        runner, "launch", side_effect=ValueError("interrupted")
                    ),
                    self.assertRaisesRegex(ValueError, "interrupted"),
                ):
                    runner.collect(args)
                with self.assertRaisesRegex(ValueError, "sequence"):
                    runner.collect(args)
                args.records = parent / "success"
                for phase in review.PANELS:
                    args.panel = phase
                    runner.collect(args)
                headers, selected, _, attempts = review.read(args.records, cfg["study"])
                self.assertEqual(len(headers), 4)
                self.assertEqual(len(selected["b"]), 64)
                with self.assertRaisesRegex(ValueError, "existing panel"):
                    runner.collect(args)
                attempts[0].write_text("{}")
                with self.assertRaisesRegex(ValueError, "registration"):
                    review.read(args.records, cfg["study"])

    def test_pressure_failure_and_seed_checks(self):
        for pressure, load in ((None, 0), (100, 0), (0, 1.76)):
            with self.assertRaisesRegex(ValueError, "pressure"):
                panel.check_load({"load": [load, 0, 0], "pressure_10s": pressure})
        seeds = list(range(10**7, 10**7 + 38))
        identity = hashlib.sha256("".join(f"{s}\n" for s in seeds).encode()).hexdigest()
        panel.check_seeds(seeds, identity)
        with self.assertRaisesRegex(ValueError, "commitment"):
            panel.check_seeds(seeds[::-1], identity)
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                runner, "load", return_value={"load": [0, 0, 0], "pressure_10s": 0}
            ),
        ):
            with self.assertRaisesRegex(ValueError, "fit failed"):
                runner.launch(
                    [sys.executable, "-BS", "-c", "raise SystemExit(3)"],
                    {},
                    Path(tmp) / "run",
                    3157,
                    3157,
                    0,
                )
            self.assertTrue((Path(tmp) / "run/process.log").exists())

    def test_missing_and_additional_attempts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                review.files(folder, "json")
            for phase in ("develop", "validation", "a", "b"):
                (folder / f"aarch64-{phase}.json").touch()
            self.assertEqual(len(review.files(folder, "json")), 4)
            (folder / "retry.json").touch()
            with self.assertRaises(ValueError):
                review.files(folder, "json")


if __name__ == "__main__":
    unittest.main()
