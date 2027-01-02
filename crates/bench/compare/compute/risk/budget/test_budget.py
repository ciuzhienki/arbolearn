# usage: python3 -BS test_budget.py
"""Small offline checks, with optional Rust collection and independent replay."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import bridge
import evidence
import quality
import rules


def tie_pool():
    row = (-24.0, 1.0, 0.0, 0.0, 1.0, 0.0)
    views = {k: row for k in (*bridge.FIXED, *(f"L{i}" for i in range(7)))}
    task = evidence.Task(0, 2, 0.01, [(1, 16)] * 4, [views] * 4)
    plans = {t: evidence.assign(t, [(1, 16)] * 6) for t in bridge.THRESHOLDS}
    return evidence.Pool([task] * 6, plans)


class Cases(unittest.TestCase):
    def test_order_zero_counts_and_boundary(self):
        self.assertEqual(evidence.assign(4, [(1, 16)] * 6), (7, 7, 7, 7))
        self.assertEqual(
            evidence.assign(4, [(15, 16)] * 4 + [(0, 0), (1, 16)]), (49, 48, 7, 3)
        )
        self.assertEqual(evidence.assign(4, [(0, 16)] * 6), (7, 0, 7, 0))
        task = tie_pool().tasks[0]
        task.views[0]["Interrupt"] = None
        self.assertEqual(task.guard(0, 4)[0], -24)
        self.assertIsNone(task.guard(0, 3))

    def test_selection_and_costs(self):
        pool = tie_pool()
        data = {(k, "main"): [pool] for k in bridge.SELECT}
        data["blind1", "transfer"] = []
        choice, _ = rules.choose(data)
        self.assertEqual([choice[k] for k in bridge.ORDER], [1, 1, 1, 1, 0])
        self.assertEqual(choice["Champion"], "Fixed")
        choice["Quota"] = 4
        tasks = list(rules.variants(pool, choice))
        for k in ("Quota", "Stop", "Matched", "Rotation", "Champion", "Turn", "Count"):
            self.assertEqual(sum(cost[k] for _, _, cost in tasks), 18144)
        self.assertEqual(sum(cost["First"] for _, _, cost in tasks), 12960)

    def test_one_pool_is_one_observation(self):
        self.assertEqual(quality.block([1, 3, 5, 7], 2), [2, 6])
        with self.assertRaises(ValueError):
            quality.block([1, 3, 5], 2)
        self.assertLess(bridge.upper(11, 4096), 0.005)
        self.assertGreater(bridge.upper(12, 4096), 0.005)
        self.assertLess(bridge.lower([0.0] * 4096, quality.WIDTH), -0.13)

    def test_two_severe_draws_in_one_pool(self):
        clean = (-24.0, 1.0, 0.0, 0.0, 1.0, 0.0)
        severe = (-201.0, 0.6, 0.5, 0.4, 2.0, 0.0)
        x = tie_pool().tasks[0]
        rows = [
            (x, {"a": severe if i < 2 else clean, "b": clean}, {}) for i in range(8)
        ]
        gate, _ = quality.check_range(rows, 3, "a", "b")
        values = dict(zip(quality.HARM.split(), gate, strict=True))
        self.assertEqual(values["severe_new"], 2)
        self.assertEqual(values["pools_new"], 1)
        self.assertEqual(values["met"], 0)
        lo = bridge.bounds([-1.0, 1.0], 0.05)[1]
        self.assertAlmostEqual(lo, -1.95996398454, places=10)

    def test_budget_change_breaks_prefix(self):
        code = [0, 0, 0, 0, 10**6, 0]
        evidence.crosscheck(["50100010"], ["50106010"], code)
        self.assertEqual(code, [1, 2, 1, 1, 2, 2])

    def test_reject_changed_mask(self):
        with self.assertRaisesRegex(ValueError, "wrong plan"):
            rows = iter(
                [["pool", "0", *(["1:16"] * 6)], ["plan", "1", "56", "7", "7", "7"]]
            )
            evidence.pool(rows, 1, 0, False, None, [], {})

    def test_archive_required(self):
        with TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, "-BS", bridge.HERE / "review.py", "--records", tmp],
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(out.returncode, 0)
            self.assertIn(b"missing or extra record", out.stderr)


def smoke():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        program = bridge.build(path)
        binary = path / "tests"
        subprocess.run(
            [
                *bridge.RUST,
                "--test",
                "--extern",
                f"arbolearn={path}/libarbolearn.rlib",
                path / "reuse/collect.rs",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary, "--test-threads=1"], check=True)
        seeds = {
            k: 1234 + i * 2**20 for i, k in enumerate((*bridge.SELECT, *bridge.BLIND))
        }
        select = dict.fromkeys(bridge.SELECT, (2, 0))
        blind = dict.fromkeys(bridge.BLIND, (2, 1))
        bridge.collect(program, path, seeds, select)
        dev, _, _ = evidence.replay(path, path, seeds, select)
        picked, _ = rules.choose(dev)
        bridge.collect(program, path, seeds, blind, picked)
        panels, charges, prefix = evidence.replay(path, path, seeds, blind, picked)
        bridge.require(sum(sum(v[4:8]) for v in charges) == 9936 * 36, "wrong total")
        bridge.require(sum(v[5] for v in prefix) > 0, "missing budget differences")
        summary = quality.summarize(panels, picked, path)
        for name, tsv in summary.items():
            cols = [len(row.split("\t")) for row in tsv.splitlines()]
            bridge.require(len(set(cols)) == 1, f"table shape {name}")
        print("Replayed development, selection, and both synthetic blind panels.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:
        unittest.main()
