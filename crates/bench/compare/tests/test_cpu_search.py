"""Offline checks for the CPU search probes. No native extension or JAX required."""

import re
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4]
PROBES = ROOT / "crates/bench/compare/cpu/search"
sys.path[:0] = [str(PROBES), str(ROOT / "crates/device/bench")]

import cpu_restarts as repeats
import cpu_segments as cpu
import pc_sample as pc


def readings(groups):
    counts = [groups if k in cpu.PER_GROUP else 1 for k in cpu.PHASES]
    counts[cpu.PHASES.index("merge")] = groups if groups > 1 else 0
    return [n * 10 for n in counts] + counts


class Segments(unittest.TestCase):
    def test_phase_order_and_time_conservation(self):
        # The temporary Rust extension sends a flat vector by enum index.
        patch_text = (PROBES / "segments.patch").read_text()
        phases = patch_text.split("pub enum Phase {", 1)[1].split("}", 1)[0]
        labels = re.findall(r"\b[A-Z]\w+\b", phases)
        self.assertEqual(tuple(s.lower() for s in labels), cpu.PHASES)
        for groups in (1, 2, 17, 32):
            ns, counts = cpu.split(readings(groups), 3000)
            self.assertEqual(sum(ns), 3000)
            self.assertEqual(counts["rollout"], groups)
            self.assertEqual(counts["merge"], 0 if groups == 1 else groups)

    def test_missing_marks_and_impossible_clocks(self):
        raw = readings(1)
        for i, value in [
            (0, -1),
            (1, True),
            (2, 3000),
            (cpu.PHASES.index("merge"), 1),
            (-1, 0),
            (len(cpu.PHASES) + cpu.PHASES.index("workspace"), 2),
        ]:
            malformed = raw.copy()
            malformed[i] = value
            with self.assertRaises(ValueError):
                cpu.split(malformed, 3000)
        for bad in (raw[:-1], readings(0)):
            with self.assertRaises(ValueError):
                cpu.split(bad, 3000)

    def test_tail_uses_the_same_whole_calls_in_every_phase(self):
        def row(total, first):
            return [
                total,
                *([0] * (len(cpu.SAMPLES) - 1)),
                first,
                *([0] * (len(cpu.PHASES) - 1)),
                total - first,
            ]

        # The first phase is fastest in the longest whole calls.
        rows = [row(10, 9)] * 17 + [row(20, 4)] * 2 + [row(40, 0)]
        report = cpu.parts(rows, {"prepare": 1}, [1])
        self.assertEqual(report["tail_count"], 3)
        self.assertEqual(report["tail_cut_ns"], 20)
        self.assertEqual(report["columns"]["prepare"]["tail_fraction"], 8 / 80)
        self.assertEqual(report["columns"]["prepare"]["pooled_fraction"], 161 / 250)
        self.assertEqual(report["columns"]["outside"]["tail_fraction"], 72 / 80)


class Restarts(unittest.TestCase):
    def test_balanced_placement_and_predecessor(self):
        from collections import Counter
        from itertools import pairwise

        for n in (2, 3, 4, 5):
            names = list(range(n))
            period = n if n % 2 == 0 else 2 * n
            starts = []
            for i in range(period):
                launch, blocks = repeats.schedule(names, i)
                starts.append(launch)
                counts = Counter(pair for row in blocks for pair in pairwise(row))
                self.assertEqual(len(counts), n * (n - 1))
                self.assertEqual(set(counts.values()), {len(blocks) // n})
            for position in zip(*starts, strict=True):
                self.assertEqual(Counter(position), Counter(names * (period // n)))

    def test_each_restart_contributes_one_ratio_and_ties_are_retained(self):
        def block(values):
            return {"median": values, "p95": [20] * len(values)}

        sample = {"case": {"baseline": block([8] * 4), "trial": block([3, 4, 4, 20])}}
        result = repeats.compare([sample] * 12)["case", "trial"]
        self.assertEqual(result["median"]["ratios"], [0.5] * 12)
        self.assertEqual(result["median"]["faster"], 12)
        self.assertEqual(result["median"]["holm_p"], 4 / 4096)
        self.assertEqual(result["p95"]["holm_p"], 1.0)
        self.assertEqual(result["p95"]["family_interval"], (1.0, 1.0))
        with self.assertRaises(ValueError):
            repeats.compare([sample, {"case": {"baseline": block([8] * 4)}}])
        for bad in ([], [9] * 3, [True] * 4, [0] * 4, [float("nan")] * 4):
            with self.assertRaises(ValueError):
                repeats.compare(
                    [
                        sample,
                        {"case": {"baseline": block(bad), "trial": block([9] * 4)}},
                    ]
                )

    def test_installations_require_distinct_names_and_directories(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            control, trial = (Path(tmp) / x for x in ("a", "b"))
            for root in (control, trial):
                package = root / "arbolearn_native"
                package.mkdir(parents=True)
                (package / "__init__.py").touch()
            good = f"trial={trial}"
            self.assertEqual(
                repeats.installations(control, [good])["trial"], trial.resolve()
            )
            for invalid in (
                [good, good],
                [f"trial={control}"],
                [f"baseline={trial}"],
                ["trial="],
            ):
                with self.assertRaises(ValueError):
                    repeats.installations(control, invalid)


class Samples(unittest.TestCase):
    def test_workload_binary_seed_and_affinity_are_required(self):
        run = {"seed": 2, "arch": "aarch64", "cpu_affinity": [1]}
        digests = {"workload_sha256": "a" * 64, "extension_sha256": "b" * 64}
        info = run | digests | {"case": "test"}
        prior = run | {
            "results": {"test": {"workers": {"A": digests | {"affinity": [1]}}}}
        }
        pc.check_prior(info, prior)
        for k, v in (
            ("seed", 7),
            ("arch", "x86_64"),
            ("cpu_affinity", [2]),
            ("workload_sha256", "c" * 64),
            ("extension_sha256", "d" * 64),
        ):
            with self.assertRaises(ValueError):
                pc.check_prior(info | {k: v}, prior)

    def test_symbol_counts_include_unknowns_and_distinguish_inline_frames(self):
        text = "0x10\ninner::habcdef0123456789\n/dev/build/lib.rs:29\nouter\n??:0\n0x12\n??\n??:0\n"
        with patch.object(pc.subprocess, "run", return_value=Mock(stdout=text)):
            stacks = pc.symbols(Path("image"), [16, 18])
        records = [({16: 3, 18: 1}, {"extension_hits": 4})]
        report = pc.summarize(records, stacks)
        self.assertEqual(report["unknown_hits"], 1)
        self.assertEqual(report["outermost_functions"][0]["name"], "outer")
        self.assertEqual(report["source_lines"][0]["name"], "inner lib.rs:29")
        self.assertEqual(
            report["innermost_functions"][0]["fraction_of_extension"], 0.75
        )
        with self.assertRaises(ValueError):
            pc.summarize([({16: 3}, {"extension_hits": 4})], stacks)
        with self.assertRaises(ValueError):
            pc.summarize([({18: 1}, {"extension_hits": 1})], stacks)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux sampling clock")
    def test_failed_search_releases_the_timer(self):
        tick = Mock(return_value=0)
        with (
            patch.object(pc.os, "listdir", return_value=["one"]),
            patch.object(pc.signal, "getsignal", return_value=pc.signal.SIG_DFL),
            patch.object(pc.signal, "getitimer", side_effect=[(0, 0), (0.01, 0.01)]),
            patch.object(pc.signal, "pthread_sigmask", return_value=set()),
            patch.object(pc.c, "CDLL", return_value=Mock(profil=tick)),
            self.assertRaisesRegex(RuntimeError, "search failed"),
        ):
            pc.profile(
                Mock(side_effect=RuntimeError("search failed")), (None, 0, 2, 10), 1
            )
        self.assertEqual(tick.call_count, 2)
        tick.assert_called_with(None, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
