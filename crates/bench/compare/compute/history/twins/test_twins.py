"""Independent synthetic checks without collections or blind observations."""

import io
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import accounting
import audit_twins
import outcomes as o
import policies as p
import read_twins as r
import worlds as w
from values import Case, evaluate_law, legal, score


def fixture():
    job = w.Job("recovery", 1, tuple(range(9)))

    def cells(action):
        return [(float(k == action), 0, 1) for _ in range(6) for k in range(3)]

    probes = [cells(0), cells(1), cells(2), cells(0), cells(2)]
    fits = {}
    controls = {}

    def acts(n):
        return tuple(bytes([k % 3]) * n for k in range(8))

    for v, t, main in itertools.product(w.MASKS, w.CUTS, (True, False)):
        fits[main, v, t] = r.Fit(
            cells(0 if main else 1) * 5, acts(30), acts(18), acts(96)
        )
        for name in ("P", "H", "K"):
            controls[v, t, name] = 0
    return job, probes, fits, controls


class Tests(unittest.TestCase):
    def test_coincident_anchors_and_separation(self):
        observed = (0.0, 0.125, 0.25, 0.75, 0.875, 1.0)
        for task in w.FAMILIES:
            for choices in itertools.product((0.0, 1.0), repeat=4):
                labels = [w.laws(task, choices, observed, s) for s in w.SIGNS]
                self.assertEqual(*labels)
                a, b = [w.laws(task, choices, (0.5,), s) for s in w.SIGNS]
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    self.assertEqual(x[1:], y[1:])
                    self.assertAlmostEqual(y[0] - x[0], 0.24 * (i % 3 - 1))
                for sign in w.SIGNS:
                    grid = w.laws(task, choices, w.e.MIDPOINTS, sign)
                    self.assertTrue(all(0 < row[0] < 1 for row in grid))
        for point in (0.375, 0.5, 0.625):
            self.assertNotIn(point, w.e.MIDPOINTS)

    def test_first_unsupported_visit(self):
        table = [(0.5, 1.0, 0.0)] * 18
        allowed = [(0,)] * 6
        value, outside, combined = score(table, bytes([0, 0, 1, 0, 1, 0]), allowed, 0)
        self.assertAlmostEqual(value, (3 + 2 * 0.95 + 0.95**2) / 3)
        # Two early starts each have probability 3/4, the middle pair 1 and 1/2.
        self.assertAlmostEqual(outside, 4 / 6)
        self.assertEqual(combined, 0.0)
        self.assertEqual(score(table, bytes([2] * 6), allowed)[1:], (1.0, 1.0))

    def test_selection_uses_only_observations(self):
        job, probes, fits, fixed = fixture()
        before = p.choices(job, probes, fits, fixed, 1, 336)
        for f in fits.values():
            f.gap = None
        self.assertEqual(before, p.choices(job, probes, fits, fixed, 1, 336))
        fixed_indices, inside, _ = before
        self.assertEqual(
            (fixed_indices["S"], fixed_indices["X"], fixed_indices["A"]), (0, 1, 0)
        )
        self.assertEqual(inside, [1, 2])
        self.assertEqual(p.rank([(0.0, 0.0)] * 18, [bytes(6)] * 7, 5), 5)

    def test_swap_and_oracle(self):
        job, probes, fits, fixed = fixture()
        for (_, m, t), row in evaluate_law(job, probes, fits, fixed):
            minus, plus = row.picks
            self.assertEqual((minus["I"], minus["O"]), (plus["O"], plus["I"]))
            self.assertEqual(row.bounds[t][3], 0.0)
            if m == 3:
                self.assertTrue(
                    all(q[2:] == (0.0, 0.0) for q in row.values[0].values())
                )

    def test_independent_backward_planning(self):
        task, probes, fits, _ = fixture()
        raw = fits[True, 1, 252].table
        augmented = p.planners(task.xs, raw, probes[1])
        self.assertEqual(augmented[0].anchor, bytes(30))
        self.assertEqual(augmented[0].gap[8 * 6 : 9 * 6], bytes([1]) * 6)
        for y in (task.xs, tuple(sorted((*task.xs, 0.5)))):
            coeff = list(
                p.coefficients(
                    y, [0.7 + 2 * x + 3 * x * x for x in y for _ in range(18)]
                )
            )
            for row in coeff:
                for a, b in zip(row, (0.7, 2.0, 3.0), strict=True):
                    self.assertAlmostEqual(a, b)
        for old in w.OLD:
            law = w.e.laws(old, w.e.MIDPOINTS)
            for pi in (bytes(96), bytes(range(3)) * 32):
                exact = w.m.evaluate_gap(old, pi)[0]
                self.assertAlmostEqual(score(law, pi)[0], exact)
                self.assertGreaterEqual(legal(law), exact)

    def test_joint_decision(self):
        comparisons = [
            (family, v, t, a, b, "gain" if (a, b) != ("I", "O") else "open")
            for family, v, t in itertools.product(w.FAMILIES, w.MASKS, w.BUDGETS)
            for a, b in o.PRIMARY
        ]
        self.assertEqual(o.decisions(comparisons)[-1][-1], 1)
        i = next(i for i, row in enumerate(comparisons) if row[3:5] == ("I", "K"))
        comparisons[i] = (*comparisons[i][:-1], "open")
        self.assertEqual(o.decisions(comparisons)[-1][-1], 0)
        self.assertEqual(o.decisions(comparisons)[1][-1], 1)

    def test_joint_risk(self):
        row = Case(
            0,
            (
                {"I": (-0.04,), "A": (0.0,), "P": (0.0,)},
                {"I": (0.04,), "A": (0.0,), "P": (0.0,)},
            ),
            (),
            {},
        )
        pair, tail = o.summarize(("old", 1, 336), [row] * o.N, ("I", "A"))
        self.assertEqual(pair[-1], "zero_variance")
        self.assertEqual(tail[5:10], (o.N, o.N, o.N, o.N, 0))
        self.assertEqual(o.harm(("old", 1, 336), [row] * o.N, "A")[-1], "more")
        with self.assertRaises(ValueError):
            o.summarize((), [row], ("I", "A"))

    def test_family_and_limits(self):
        self.assertEqual((o.FAMILY, o.CELLS), (72, 8))
        self.assertTrue(
            {("I", "K"), ("I", "P"), ("I", "O"), ("I", "H")}.issubset(o.PRIMARY)
        )
        self.assertLess(o.upper(5), 0.01)
        self.assertGreater(o.upper(6), 0.01)
        self.assertEqual(o.order(), 941)
        self.assertEqual(o.order(3, 0.2), 0)
        self.assertEqual(o.order(4, 0.25), 0)
        self.assertEqual(o.order(4, 5 / 16), 1)
        with self.assertRaises(ValueError):
            o.order(3, 0.01)
        count = sum(math.comb(o.N, k) for k in range(o.order() + 1))
        self.assertLessEqual(count / (1 << o.N), o.TAIL)
        self.assertGreater((count + math.comb(o.N, o.order() + 1)) / (1 << o.N), o.TAIL)
        for k in [0, 5, 90, 426]:
            x = o.upper(k)
            cdf = math.fsum(
                math.exp(
                    math.log(math.comb(o.N, j))
                    + j * math.log(x)
                    + (o.N - j) * math.log1p(-x)
                )
                for j in range(k + 1)
            )
            self.assertAlmostEqual(cdf, o.TAIL, places=13)

    def test_observations_and_families(self):
        with self.assertRaises(ValueError):
            r.cells(
                io.BytesIO(w.m.CELL.pack(1.0, 1, 1)),
                [(0.5, 0.0, 1.0)],
                42,
                [False],
                1,
                [0],
                False,
            )
        with self.assertRaises(ValueError):
            p.tune([(SimpleNamespace(family="ramp"), None, None)], score)
        self.assertEqual(w.CLOCK.size // 8, 5 + len(accounting.CLOCK_KEYS) * 16)

    def test_archive_rejects_missing_extra_and_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                audit_twins.inventory(root)
            for name in w.FILES:
                (root / name).write_bytes(b"test")
            with self.assertRaises(ValueError):
                audit_twins.audit(root, fresh=True)
            (root / "extra").touch()
            with self.assertRaises(ValueError):
                audit_twins.inventory(root)


if __name__ == "__main__":
    unittest.main()
