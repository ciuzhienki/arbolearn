"""Ordinary checks for the timing reader. No archives or GPU needed."""

import io
import math
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import jobs
from compact.collect_scalar import startup
from effects import signs
from records import layout, parse
from review import check_starts
from stress.compare import specs


class Schedule(unittest.TestCase):
    def test_all_shapes_are_eligible_and_balanced(self):
        first = jobs.verify_inputs()
        self.addCleanup(setattr, jobs, "HERE", jobs.HERE)
        jobs.HERE = jobs.HERE / "compact"
        second = jobs.verify_inputs()
        self.assertNotEqual(first, second)
        for key in (first, second):
            entries = jobs.requests(key)
            self.assertEqual(len(entries), 196)
            self.assertEqual(len({r[0] for r in entries}), 196)
            self.assertEqual(len({r[1] for r in entries}), 196)
            arms = Counter()
            for name, _, b, t, p, signal, g, l, precision, start in entries:
                w, h, _ = layout(b, t, float(g), float(l), precision)
                self.assertLessEqual(w, h)
                self.assertLessEqual(h * 4, t)
                if signal != "zero":
                    arms[name[0], signal, p, precision] += 1
                self.assertIn(start, (0, 1))
            self.assertEqual(len(arms), 96)
            self.assertEqual(set(arms.values()), {2})

    def test_stress_reaches_every_shape(self):
        inputs = list(specs())
        self.assertEqual(len(inputs), 12)
        self.assertEqual(len({s[0] for s in inputs}), len(inputs))
        patterns = set()
        for _, _, b, t, p, signal, g, l, precision, _ in inputs:
            patterns.add((signal, p, precision))
            w, h, _ = layout(b, t, float(g), float(l), precision)
            self.assertEqual(w, 64 << precision)
            self.assertEqual(h, w)
            self.assertEqual(t % w, 3 if signal == "stagger" else 0)
        self.assertEqual(len(patterns), len(inputs))

    def test_independent_cold_processes_and_missing_row(self):
        entries = jobs.requests(bytes(32))
        calls = list(startup(entries))
        self.assertEqual(len(calls), 32)
        rows = [f"cold\t{q[0]}\t{q[-1]}\t{100 + 10 * q[-1]}\t1\n" for q in calls]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "extra.tsv"
            path.write_text("".join(rows))
            table = {r[0]: r[1:] for r in check_starts(path, entries)}
            self.assertEqual(table["planes5"][0], 8)
            self.assertEqual(table["planes5"][-1], "1")
            path.write_text("".join(rows[:-1]))
            with self.assertRaisesRegex(ValueError, "missing"):
                list(check_starts(path, entries))

    def test_signs_use_shape_families(self):
        g, lo, hi, p1, p85 = signs([math.log(0.75)] * 8)
        self.assertAlmostEqual(g, 0.75)
        self.assertAlmostEqual(lo, 0.75)
        self.assertAlmostEqual(hi, 0.75)
        self.assertEqual(p1, 2 / 256)
        self.assertEqual(p85, 2 / 256)
        self.assertEqual(signs([0.0] * 8)[3:], (1.0, 1.0))
        with self.assertRaises(ValueError):
            signs([0.0] * 16)

    def test_order_work_and_truncated_capture(self):
        case = ("a0-dense-0", 1, 1, 2059, 2, "dense", "0.97", "0.85", 0, 0)
        rows = [
            "work\ta0-dense-0\t64\t256\t33\t1\t1\t1\t0\t128\t2059\t128\t128\t0000000000000000\n"
        ]
        for r in range(1, 4):
            rows.append(f"serial\ta0-dense-0\t{r}\t22\t11\t0\n")
        for r in range(1, 7):
            for j in range(3):
                mode = jobs.MODES[(r + j) % 3]
                rows.append(
                    f"pair\ta0-dense-0\t{r}\t{j}\t{mode}\t{(r + j) % 2}\t12\t6\n"
                )
        a = parse(io.StringIO("".join(rows)), case, 6)
        self.assertEqual(a.ratio("upload", 1), 0.5)
        for invalid in (
            rows[:-1],
            rows[:4] + [rows[5], rows[4]] + rows[6:],
            [rows[0].replace("\t128\t2059", "\t129\t2059")] + rows[1:],
            [rows[0].replace("\t33\t1", "\t30\t1")] + rows[1:],
            [rows[0], rows[1].replace("\t0\n", "\tnan\n"), *rows[2:]],
        ):
            with self.assertRaises(ValueError):
                parse(io.StringIO("".join(invalid)), case, 6)


if __name__ == "__main__":
    unittest.main()
