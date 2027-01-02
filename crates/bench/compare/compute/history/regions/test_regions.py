"""Synthetic tests for the withheld region, paired comparisons, and data checks."""

import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiment as e
import results as r


class RegionTests(unittest.TestCase):
    def test_layout_and_regression(self):
        for side in (0, 1):
            xs = e.Job("recovery", 0, False, (1, 2, side)).support
            self.assertEqual(len(xs), 5)
            self.assertTrue(all(x <= 0.25 or x >= 0.75 for x in xs))
            self.assertEqual(xs[2], (0.25, 0.75)[side])
            local, quad = e.regressors(xs)
            for x, a, b in zip(e.MIDPOINTS, local, quad, strict=True):
                self.assertTrue(0.25 < x < 0.75)
                for degree in range(3):
                    self.assertAlmostEqual(
                        sum(w * t**degree for t, w in zip(xs, b, strict=True)),
                        x**degree,
                    )
                self.assertAlmostEqual(
                    sum(w * t for t, w in zip(xs, a, strict=True)), x
                )
                self.assertEqual(sum(v > 0 for v in a), 2)
        for p in ("development", "validation"):
            self.assertTrue(
                all(j.task == "recovery" and not j.blind for j in e.jobs(p, "fixture"))
            )

    def test_probe_isolation(self):
        job = e.Job("recovery", 1, True, (1, 2, 1))

        def decode(selected, y):
            raw = io.BytesIO(
                e.study.CELL.pack(0.0, 0) * 90
                + bytes([selected])
                + (
                    bytes(30)
                    + e.PROBE.pack(0.0, 0)
                    + e.NEURAL.pack(*([1.0, 0.0, y] * 96))
                )
                * 7
                + bytes(e.BASELINE.size * 2)
            )
            with patch.object(e, "laws", return_value=[(0.5, 0.0, 0.0)] * 90):
                return e.training(raw, job, 336, [0] * 90, 4)

        self.assertEqual(decode(4, 0.0)[0], decode(4, 10.0)[0])
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            decode(1, 0.0)

    def test_starts_and_order(self):
        with patch.object(
            e,
            "laws",
            return_value=[(0.5, a, 0.0) for _ in range(96) for a in (0.0, 1.0, 2.0)],
        ):
            value, regret, agreement, optimal, _, gap, first, ties = r.score(
                "fixture", (0.0, 1.0, 2.0) * 96
            )
        self.assertAlmostEqual(first, 2 * (1 + 0.95 + 0.95**2))
        self.assertAlmostEqual(value, 2 * (3 + 2 * 0.95 + 0.95**2) / 3)
        self.assertEqual((regret, agreement, optimal, ties), (0.0, 1.0, 1.0, 0))
        self.assertAlmostEqual(gap, 0.0)

    def test_only_material_improvement_overrides_fixed(self):
        job = e.Job("recovery", 1, False, (5, 6, 0))
        for d, expected in ((0.999e-10, 4), (1.001e-10, 2), (0.01, 2)):
            raw = io.BytesIO(
                b"".join(
                    e.study.CELL.pack(336 * 30 * d * (i == 1), 0) for i in range(90)
                )
                + bytes([expected])
                + b"".join(
                    bytes([j in (2, 5)])
                    + bytes(29)
                    + e.PROBE.pack(d * (j in (2, 5)), 0)
                    for j in range(7)
                )
            )
            with patch.object(
                e,
                "laws",
                return_value=[(0.5, 30 * d * (i == 1), 0.0) for i in range(90)],
            ):
                self.assertEqual(e.training(raw, job, 336, [0] * 90, 4)[0], expected)

    def test_costs_and_quantiles(self):
        ns = {
            task: {str(t): dict.fromkeys(e.TIMERS, 1024) for t in e.records.BUDGETS}
            for task in e.TASKS
        }
        panels = {p: {"table_bytes": 1440, "ns": ns, "seconds": 1.0} for p in e.PANELS}
        costs = list(r.costs(panels, (3, 6)))
        self.assertEqual(costs[1][3:11], (30240, 336, 10080, 260, 0, 0, 9800, 1816))
        self.assertEqual(costs[3][7:11], (210, 210, 22136, 1816))
        self.assertEqual(costs[4][7:11], (0, 90, 2160, 288))
        self.assertEqual(costs[5][7:11], (0, 90, 2592, 432))
        self.assertEqual(costs[6][3:7], (60480, 672, 20160, 500))
        info = list(r.overhead({"panels": panels, "control_seconds": 0.5}))
        self.assertEqual(info[1][1:], (64, 43008, 3870720, 26880, 0, 1.0, 0.5))
        pairs = {("toy", k, "uniform"): [0.0] * 2048 for k in range(20)}
        with patch.object(r, "resampled", return_value=iter([list(range(r.DRAWS))])):
            rows = r.contrasts(pairs)
            next(rows)
            limits = next(rows)[-3:-1]
        self.assertEqual([v * 1024 * r.SCALE for v in limits], [81, r.DRAWS - 82])

    def test_direction_and_pair_bound(self):
        for n in (11, 47):
            for k in range(n):
                p = r.upper(k, n)
                self.assertAlmostEqual(
                    sum(
                        math.comb(n, j) * p**j * (1 - p) ** (n - j)
                        for j in range(k + 1)
                    ),
                    r.ALPHA,
                )
        self.assertLess(r.upper(1, 1024), 0.01)
        self.assertGreater(r.upper(2, 1024), 0.01)
        self.assertEqual(
            r.decide(0.001, 0.002, 0.001, 0.001, 0.01, 0.0), "forward_risk"
        )
        self.assertEqual(r.decide(-0.002, -0.001, -0.001, -0.001, 0.01, 0.0), "loss")
        self.assertEqual(r.decide(-0.0004, 0.0004, -0.0001, 0.0002, 0.0, 0.0), "parity")

    def test_exchange_preserves_models(self):
        def synthetic(_folder, _name, _root, _controls):
            for i in range(1024):
                choice = i % 2
                rows = [(0.002 if j == choice else 0.0,) + (0.0,) * 7 for j in range(9)]
                for t in e.records.BUDGETS:
                    for task in e.TASKS:
                        yield (
                            e.Job(task, i, True, (7, 8, i)),
                            t,
                            (choice, [0.0] * 7, [0.0] * 7, [0] * 7, rows),
                        )

        with (
            patch.object(e, "read", synthetic),
            patch.object(r, "score", lambda _task, q: q),
            patch.object(r, "DRAWS", 128),
        ):
            out = r.evaluate(None, {"a": "a", "b": "b"}, (0, 0))
        changes = [
            s.split("\t")
            for s in out["contrasts.tsv"].splitlines()
            if "\texchange\t" in s
        ]
        self.assertEqual(len(changes), 4)
        self.assertTrue(all(v[3] == "2048" and v[-1] == "gain" for v in changes))

    def test_missing_archive(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing region records"),
        ):
            r.report(Path(tmp))


if __name__ == "__main__":
    unittest.main()
