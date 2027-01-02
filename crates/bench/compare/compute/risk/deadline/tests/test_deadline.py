"""Offline arithmetic, error handling, and compiled skill tests."""

import argparse
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import Decision, Tape, allocation, enumerate_menus, independent
from build import archive, compile_trial
from results import Work, finalists, reachable
from review import verify
from statistics_check import ALPHA, Cell, cdf, lower_tail, minimum_gain, upper


class Deadline(unittest.TestCase):
    def test_terminal_shortfall(self):
        p = [0.0] * 20
        p[1] = 1.0
        x = independent(p, False, 22, 31)
        self.assertEqual(
            x, (-517.0, 0.0, 1.0, 4.0, 1.0, 317.0, 22.0, 0.0, 0.0, 12.0, 22.0, 5.0)
        )

    def test_missed_release(self):
        p = [0.0] * 20
        p[9] = p[11] = p[13] = p[19] = 1.0
        x = independent(p, False, 22, 31)
        self.assertEqual((x[0], x[2], x[7], x[8]), (-22.0, 0.0, 2.0, 1.0))

    def test_binomial_upper(self):
        self.assertLess(upper(2048, 3), 0.005)
        self.assertGreater(upper(2048, 4), 0.005)
        for n in (3, 12):
            for k in range(n):
                p = upper(n, k)
                q = sum(
                    math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1)
                )
                self.assertAlmostEqual(q, ALPHA)
                self.assertAlmostEqual(q, cdf(n, k, p))

    def test_weighted_tail(self):
        self.assertAlmostEqual(lower_tail(list(range(30))), 1 / 3)
        cell = Cell()
        d = Decision(1, 2, 0, 0.25, (), (-10.0, -30.0, 0.6, 0.1), ())
        cell.add([-5.0, -0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], d, (-10.0, 0.6), (1, 0))
        self.assertEqual(
            (cell.bad, cell.end, cell.end_cost, cell.end_miss), (0, 0.25, 0.25, 0.25)
        )

    def test_equivalent_literal_finalists(self):
        for family in (0, 1):
            self.assertEqual(reachable(family, 22, 11), reachable(family, 22, 27))
            self.assertNotEqual(reachable(family, 26, 11), reachable(family, 26, 27))
            key = (family, 22, 0, "Literal")
            self.assertEqual(finalists(key, [11, 27, 31]), [11, 31])

    def test_noiseless_reenumeration(self):
        code, table = enumerate_menus((0.0,) * 20, False, 22)
        self.assertEqual(code, 31)
        self.assertEqual(independent((0.0,) * 20, False, 22, table)[0], -14.0)

    def test_no_unpaid_draw(self):
        tape = Tape((), (), tuple(range(10)), 0)
        line = b"P 0 0 0 0 0 0 0 .a -".split()
        with self.assertRaises(ValueError):
            allocation(tape, [], line)

    def test_free_controls_pay_no_probe_premium(self):
        for name in ("zero", "zeroRoute", "zeroRefresh", "zeroFree", "literal"):
            self.assertAlmostEqual(minimum_gain(name, 300), 0.15)
            self.assertAlmostEqual(minimum_gain(name, 200), 0.1)
        self.assertEqual(minimum_gain("feedback", 300), 0.1)
        self.assertEqual(minimum_gain("paired", 300), 0.0)

    def test_missing_archive_or_lock(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                archive(folder)
            p = folder / "controls.tsv"
            p.write_text("changed")
            with self.assertRaises(ValueError):
                verify("original", p)

    def test_work_and_failure_attribution(self):
        ledger = Work({200: 5})
        shared = Decision(0, 3, 0, 0.0, (), (), ())
        failed = shared._replace(solves=64, failed=1)
        ledger.record(200, 0, "shared", shared)
        ledger.record(200, 1, "shared", failed)
        ledger.record(200, 0, "tuned", failed)
        self.assertFalse(ledger.blocked(200, "paired"))
        self.assertTrue(ledger.blocked(200, "literal"))
        self.assertEqual(ledger.mean(200, "shared"), 4)
        self.assertEqual(ledger.mean(200, "tuned"), 65)
        ledger.record(0, 0, "tuned", failed)
        self.assertTrue(ledger.blocked(300, "zero"))
        self.assertFalse(ledger.blocked(300, "tuned"))

    def test_rust(self):
        with TemporaryDirectory() as tmp:
            binary = compile_trial(Path(tmp), "test")
            subprocess.run([binary, "--test-threads=1"], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lint", action="store_true")
    if cli.parse_args().lint:
        for mode in ("lint", "test-lint"):
            with TemporaryDirectory() as tmp:
                compile_trial(Path(tmp), mode)
    else:
        unittest.main(argv=[__file__])
