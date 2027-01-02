"""Ordinary offline checks with a tiny sampler fixture and synthetic histories."""

import itertools
import lzma
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import model
import panel
import review
import runner

SEED = 7691
TOKEN = "1" * 64
HOST = {
    "arch": "aarch64",
    "affinity": [1],
    "cpu": "implementer 0x41 part 0xd0c",
    "threads": 1,
    "clock_ns": 1,
    "governor": "unknown",
    "python": "3.14.0",
    "bits": 64,
}
CONFIG = {
    **dict.fromkeys(
        (
            "binary",
            "collector",
            "compiler_trace",
            "model",
            "runner",
            "sampler",
            "seeds",
            "source",
            "study",
            "validator",
        ),
        TOKEN,
    ),
    "arch": "aarch64",
    "cargo": "cargo 1",
    "rustc": "rustc 1",
    "cross": "cargo-zigbuild 1",
    "cargo_config": "empty",
    "compiler_overrides": False,
    "flags": panel.BUILD_FLAGS,
    "home_paths_removed": True,
    "incremental": False,
    "opt_level": 3,
    "profile": "release",
    "zig": "1",
}
LOAD = {"load": [0.4, 0.3, 0.2], "pressure_10s": 0.07}


def synthetic(trial, blind=True, seed=SEED, pid=1):
    rows = []
    for task in panel.order(model.CASES, trial):
        identity, expected = model.sample(SEED)[task]
        shift = model.CASES.index(task) + trial + (trial // 6 if blind else 0)
        paths = []
        for arm in panel.order(model.ARMS, shift) + ["resume"]:
            paths.append(
                {
                    "arm": arm,
                    "elapsed": 2_000_000,
                    "packed": 1,
                    "ready": 2,
                    "trained": 68,
                    "exported": 70,
                    "losses": TOKEN,
                    "state": TOKEN,
                    "greedy": [1] * 11,
                    "greedy_target": [2] * 11,
                    "work": {
                        **expected[arm],
                        "lookup_ns": 3,
                        "restore_ns": int(arm == "resume"),
                    },
                }
            )
        rows.append(
            {
                "seed": seed,
                "process": {
                    "pid": pid,
                    "generation": 120,
                    "tick_ns": 2,
                    "median_tick_ns": 5,
                    "warmup": panel.WARMUP,
                },
                "trial": trial,
                "workload": task,
                "replay": identity,
                "common": 51,
                "check": 31,
                "timings": paths,
            }
        )
    return rows


def series(folder, keys):
    previous = selection = None
    values = list(range(SEED, SEED + 84))
    panels = {}
    for phase in keys:
        lo, hi = panel.PANELS[phase]
        record = panel.attempt(phase, HOST, CONFIG, previous, selection)
        (folder / f"{phase}.attempt.json").write_bytes(panel.encoded(record))
        rows = []
        launches = []
        for i in range(hi - lo):
            pid = lo + i + 100
            rows.extend(synthetic(i, phase in ("a", "b"), values[lo + i], pid))
            launches.append(
                {
                    "pid": pid,
                    "elapsed_ns": 100_000_000,
                    "before": LOAD,
                    "after": LOAD,
                    "governors": ["unknown"] * 2,
                }
            )
        info = {
            **record,
            "before": LOAD,
            "after": LOAD,
            "launches": launches,
            "elapsed_ns": (hi - lo) * 101_000_000,
        }
        path = folder / f"{phase}.jsonl.xz"
        path.write_bytes(
            lzma.compress(b"".join(map(panel.encoded, [info, *rows])), preset=0)
        )
        previous = panel.digest(path)
        panels[phase] = rows
        if phase == "validation":
            chosen = folder / "selection.json"
            chosen.write_bytes(panel.encoded(panel.choose(panels)))
            selection = panel.digest(chosen)
    return values


class Sampler(unittest.TestCase):
    def test_packed_schedules_match_rust_fixture(self):
        expected = (
            "bdf117c6657ba85b7fe1ddfbfcb48cd58c7a60ce033e890e96c7f20b1a0a92cd",
            "9be1cc3b72f8354965ba68c7ada9548ed5f53c2a82603c24e4ab939cad97e0ce",
            "dc0c206b91e9c8dcee04c6bb48b129d2380fb55368869d3bceeebb53b3803b83",
            "0ce15f033e977ee07390c2ef2ad0c9c2f4e9d5bf527f54444e4e597f1d6e34b9",
            "a11748e3791a0bae76fb35b3e71aac05eeda19b30ed850d971772faaf2d49cd4",
            "2d615d03257abd77c15fbb5fa00f5711ee41829df820a6146af4153c6a9fab3b",
        )
        sample = model.sample(SEED)
        self.assertEqual(tuple(v[0] for v in sample.values()), expected)
        self.assertEqual(sample["late"][1]["prefix"]["indexed"], 372)
        self.assertEqual(sample["late"][1]["block"]["last"], 12)
        self.assertEqual(sample["small"][1]["guard"]["skips"], 384)
        self.assertEqual(sample["burst"][1]["guard"]["misses"], 120)
        self.assertEqual(sample["unique"][1]["prefix"]["indexed"], 384)
        self.assertEqual(sample["switch"][1]["guard"]["probes"], 9720)
        self.assertEqual(sample["focus"][1]["resume"]["restored"], 3)

    def test_last_lookup_discards_partial_update(self):
        rows = [[b"a", b"a", b"a"], [b"a", b"b", b"c"]]
        keep = model.ledger(rows, 2, "guard")
        discard = model.ledger(rows, 2, "block")
        self.assertEqual((keep["indexed"], keep["last"], keep["discarded"]), (1, 1, 3))
        self.assertEqual((discard["indexed"], discard["discarded"]), (0, 6))
        self.assertEqual(keep["hidden"], 2 + 4)

    def test_balanced_positions_and_transitions(self):
        for j, task in enumerate(model.CASES):
            positions = []
            pairs = []
            for i in range(36):
                tasks = panel.order(model.CASES, i)
                arms = panel.order(model.ARMS, i + i // 6 + j)
                positions.append((tasks.index(task), arms.index("guard")))
                pairs.extend(itertools.pairwise(arms))
            self.assertEqual(len(set(positions)), 36)
            for start in range(0, 36, 6):
                self.assertEqual(len({a for _, a in positions[start : start + 6]}), 6)
            self.assertEqual(set(pairs), set(itertools.permutations(model.ARMS, 2)))
            self.assertEqual({pairs.count(p) for p in pairs}, {6})

    def test_guard_can_miss_immediately(self):
        mixed = [[b"a", b"a", b"b", b"c"], [b"b", b"b"]]
        costs = model.ledger(mixed, 2, "guard")
        self.assertEqual(
            (costs["attempts"], costs["misses"], costs["indexed"]), (2, 1, 1)
        )


class Inference(unittest.TestCase):
    def test_exact_bounds_and_failure_rules(self):
        self.assertLessEqual(review.bound(23), Fraction(1, 20))
        self.assertGreater(review.bound(24), Fraction(1, 20))
        stats = dict.fromkeys(
            ("a", "b", "low", "high", "ref_first", "ref_last"), Fraction(6, 5)
        )
        self.assertEqual(review.result(stats, True), "faster")
        self.assertEqual(review.result(stats, False), "noise")
        self.assertEqual(
            review.result({**stats, "ref_last": review.MARGIN}, True), "unresolved"
        )

    def test_severe_count_and_control_guard(self):
        rows = [synthetic(i % 36)[0] for i in range(72)]
        for r in rows:
            review.times(r)["guard"]["elapsed"] = 1_500_000
        review.times(rows[0])["guard"]["elapsed"] = 2_500_000
        review.times(rows[1])["guard"]["elapsed"] = 2_500_001
        summary = review.estimates(rows, "cursor", "guard")
        self.assertEqual(summary["severe"], 1)
        self.assertEqual(summary["slower"], 2)
        self.assertEqual(review.result(summary, True), "faster")
        aa = review.estimates(rows, "cursor", "repeat")
        self.assertEqual(review.noise(rows, aa, 100)["quiet"], 1)
        self.assertEqual(review.noise(rows, aa, 151)["quiet"], 0)
        aa["ref_first"] = 1.06
        self.assertEqual(review.noise(rows, aa, 1)["quiet"], 0)

    def test_selection_tie_uses_fixed_order(self):
        data = {p: synthetic(0, False) for p in ("develop", "validation")}
        self.assertEqual(set(panel.choose(data).values()), {"cursor"})
        for row in data["validation"]:
            review.times(row)["short"]["elapsed"] = 1
            review.times(row)["block"]["elapsed"] = 2
        self.assertEqual(set(panel.choose(data).values()), {"block"})


class Integrity(unittest.TestCase):
    def test_mutations_fail(self):
        valid = synthetic(1)
        self.assertEqual(panel.check_rows(valid, SEED, panel.WARMUP, 1, True), 1)
        for path in (
            ("replay",),
            ("process", "pid"),
            ("timings", 0, "work", "hidden"),
            ("timings", 0, "state"),
            ("timings", 0, "losses"),
            ("timings", 0, "greedy", 0),
            ("timings", 0, "greedy_target", 0),
            ("timings", 6, "work", "restored"),
            ("timings", 0, "ready"),
            ("timings", 1, "arm"),
            ("process", "median_tick_ns"),
        ):
            altered = deepcopy(valid)
            parent = altered[0]
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = 0
            with self.subTest(path=path), self.assertRaises(ValueError):
                panel.check_rows(altered, SEED, panel.WARMUP, 1, True)

    def test_unavailable_host_and_invalid_clock(self):
        panel.check_metadata(HOST, CONFIG)
        panel.check_load(LOAD)
        with self.assertRaises(ValueError):
            panel.check_load({**LOAD, "pressure_10s": 10.1})
        with self.assertRaises(ValueError):
            panel.check_load({**LOAD, "load": [1.8, 1.2, 0.3]})
        with self.assertRaises(ValueError):
            panel.check_metadata({**HOST, "clock_ns": 0}, CONFIG)
        with self.assertRaises(ValueError):
            panel.check_metadata(HOST, {**CONFIG, "extra": "path"})

    def test_missing_or_extra_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                panel.read(folder, panel.PANELS, HOST, CONFIG, [])
            runner.write_new(folder / "develop.attempt.json", b"interruption")
            with self.assertRaises(FileExistsError):
                runner.write_new(folder / "develop.attempt.json", b"overwritten")
            with self.assertRaises(ValueError):
                panel.read(folder, [], HOST, CONFIG, [])

    def test_missing_archive_selection_or_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            values = series(folder, panel.PANELS)
            with patch.object(panel, "sample", return_value=model.sample(SEED)):
                headers, rows, ids, *_ = panel.read(
                    folder, panel.PANELS, HOST, CONFIG, values
                )
                self.assertEqual(len(ids), 84)
                self.assertEqual(len(review.totals(headers, rows).splitlines()), 5)
                summary = review.comparisons(rows, 1)
                self.assertEqual(len(summary["summary.tsv"].splitlines()), 25)
                for filename in ("selection.json", "a.attempt.json", "b.jsonl.xz"):
                    item = folder / filename
                    saved = item.read_bytes()
                    item.unlink()
                    with self.assertRaises(ValueError):
                        panel.read(folder, panel.PANELS, HOST, CONFIG, values)
                    item.write_bytes(saved)
                (folder / "selection.json").write_text("{}")
                with self.assertRaises(ValueError):
                    panel.read(folder, panel.PANELS, HOST, CONFIG, values)

    def test_seed_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.txt"
            path.write_bytes(b"12345678\n" * 84)
            with self.assertRaises(ValueError):
                panel.seeds(path, panel.digest(path))
            path.write_text("".join(f"{10**7 + i}\n" for i in range(84)))
            self.assertEqual(len(panel.seeds(path, panel.digest(path))), 84)
            with self.assertRaises(ValueError):
                panel.seeds(path, TOKEN)


if __name__ == "__main__":
    unittest.main()
