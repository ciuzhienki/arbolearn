# usage: python3 -BS test_first.py [--native]
"""Small deterministic cases. Never read the registered histories."""

import argparse
import json
import subprocess
import tempfile
import unittest
from decimal import localcontext
from pathlib import Path

from audit_first import check_observations, inspect, replay
from collect_first import build, lines
from tables_first import bottom, boundary, cross, guards, upper
from world import METHODS, POSITIONS, REGIMES, TASKS, N, process, sample

NATIVE = False


class Check(unittest.TestCase):
    def test_draws(self):
        for task in TASKS:
            anchor, logs = sample("d" * 64, task, 3)
            self.assertEqual((anchor, tuple(logs)), replay("d" * 64, task, 3))
            for count, log in enumerate(logs, 1):
                for row in log:
                    self.assertEqual(sum(v[0] for v in row), 256)
                    self.assertEqual(sum(v[0] > 0 for v in row), count)
            self.assertFalse(any((x * 8).denominator == 1 for x in POSITIONS))

    def test_shift(self):
        for task, want in zip(TASKS, (17, 14, 11), strict=True):
            policies = []
            for law in REGIMES:
                check_observations(task, law)
                m = process(task, law)
                policy = [row.index(max(row)) for row in m.actions]
                self.assertAlmostEqual(m.evaluate(policy)[0], m.top)
                policies.append(policy)
            self.assertEqual(sum(x != y for x, y in zip(*policies, strict=True)), want)
        self.assertAlmostEqual(process("buffer", "source").top, 0.2983815, places=6)

    def test_limit(self):
        for label, expected in zip(REGIMES, (4, 7), strict=True):
            m = process("buffer", label)
            policy = [row.index(max(row)) for row in m.actions]
            count = sum(policy[j : j + 6 : 2] == [1, 2, 1] for j in range(0, 48, 6))
            self.assertEqual(count, expected)

            # Holding, buying, then holding at one coordinate is impossible
            # with a linear time contrast. Relax by forbidding one decision.
            def forbid(i, m=m, policy=policy):
                values = [0.0] * 48
                for k in reversed(range(48)):
                    j = k - k % 2 + 2
                    values[k] = max(
                        r
                        + (
                            0
                            if k % 6 >= 4
                            else 0.95 * ((1 - p) * values[j] + p * values[j + 1])
                        )
                        for a, (r, p) in enumerate(m.cells[k])
                        if k != i or a != policy[i]
                    )
                return m.mean(values)

            floor = sum(
                m.top - max(forbid(i) for i in (j, j + 2, j + 4))
                for j in range(0, 48, 6)
                if policy[j : j + 6 : 2] == [1, 2, 1]
            )
            self.assertAlmostEqual(
                floor, 0.0007955318 if label == "source" else 0.0028310563, places=9
            )

    def test_tail(self):
        v = [-2.0, -1.0, -1.0, -1.0] + [0.0] * 16
        self.assertEqual(bottom(v), -1.5)
        self.assertEqual(boundary(v)[:4], [1.0, 1.0 / 3, 1.0 / 3, 1.0 / 3])
        self.assertEqual(
            cross([-0.03, -0.04, 0.06, 0], [-0.04, 0.07, 0.025, 0.01]),
            (2, 1, 1, 2, 1, 2, 1, 2),
        )
        self.assertLess(upper(7), 0.10)
        self.assertGreater(upper(8), 0.10)
        self.assertAlmostEqual(upper(0), 1 - (0.05 / 6) ** (1 / N))

    def test_rules(self):
        class Fake:
            def __init__(self, n):
                self.z = [1.0] * N
                self.high = [i < n for i in range(N)]

        cell = {m: Fake(3) for m in METHODS}

        sample = {("buffer", 1, "source"): cell}
        cell["FQI"] = Fake(7)
        self.assertEqual(guards(sample, 1, "FQI")[-1], 1)
        cell["FQI"] = Fake(8)
        self.assertEqual(guards(sample, 1, "FQI")[-1], 0)
        cell["FQI"] = Fake(1)
        cell["FQI"].z[0] = 0.0
        self.assertEqual(guards(sample, 1, "FQI")[-1], 0)

    def test_interpolation_order(self):
        # Two terminal decisions at distant donors. Each donor earns one,
        # while the midpoint offers one half under either action.
        values = [(1, 0), (0, 1)]
        self.assertEqual(sum(max(row) for row in values) / 2, 1.0)
        self.assertEqual(max(sum(pair) / 2 for pair in zip(*values, strict=True)), 0.5)

    def test_native(self):
        if not NATIVE:
            self.skipTest("pass --native to compile the independent driver")
        with tempfile.TemporaryDirectory() as temp, localcontext() as ctx:
            ctx.prec = 44
            worker = build(Path(temp))
            subprocess.run([worker, "tests::", "--test-threads=1"], check=True)
            for task in TASKS:
                for line in lines("c" * 64, task, worker, 1):
                    raw, body = line.split(b"\t")
                    _, _, anchors, counts = json.loads(raw)
                    fit = json.loads(body)
                    _, error = inspect(anchors, counts, fit)
                    self.assertLess(error, 1e-8)
            fit["values"][2][3][4][1] += 1
            with self.assertRaises(ValueError):
                inspect(anchors, counts, fit)
            fit["weights"][0][2] += 0.25
            with self.assertRaisesRegex(ValueError, "residual|coefficients"):
                inspect(anchors, counts, fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    NATIVE = parser.parse_args().native
    unittest.main(argv=["first"])
