"""Exercise paired arithmetic and input rejection without any measured clocks."""

import contextlib
import io
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import check
from clocks import ORDERS, PANELS, count, split

CASE = ("teacher", 32)
WORK = count([[0] * 8], 32, False)
EXTRA = {"a": 10, "b": 30}


def example(order, inner=0, b=90):
    rows = []
    for i in range(38):
        block, pos = divmod(i - 2, 18)
        x = pos in (0, 1, 4, 5, 6, 7, 8, 15, 16)
        first_slot = i == 0 if i < 2 else x != bool(block)
        slot = "X" if first_slot else "Y"
        source = order[0 if slot == "X" else 1]
        ns = 100 if source == "a" else b
        if i == 0:
            ns += 40
        if i == 8 and source == "a":
            ns += inner
        if i >= 2 and pos in (0, 9):
            ns += 1000
        rows.append([i, slot, 0, ns, 0, 20 if source == "b" else 0])
    return rows


def panels(deltas, ties=0):
    return {
        (p, o): {
            CASE: split(
                example(o, deltas[p], 100 if p < ties else 90), CASE, o, 0, EXTRA, WORK
            )
        }
        for p in PANELS
        for o in ORDERS
    }


class Clocks(unittest.TestCase):
    def test_calls_stay_separate(self):
        work = count([[1, 2, 1, 2], [1, 2, 1, 3]], 32, False)
        self.assertEqual(work, (2, 8, 8, 5, 6, 256, 192))
        self.assertEqual(count([[1, 1, 1, 1]], 32, True).solved_b, 4)

    def test_link_order_and_cost(self):
        ab, ba = (split(example(o), CASE, o, 0, EXTRA, WORK) for o in ORDERS)
        self.assertEqual(ab.ratio("first"), Fraction(90, 140))
        self.assertEqual(ba.ratio("first"), Fraction(130, 100))
        self.assertEqual(ab.ratio("cold", True), Fraction(140, 150))
        for sample in (ab, ba):
            self.assertEqual(sample.total("a", "main"), 800)
            self.assertEqual(sample.ratio("main", True), Fraction(11, 10))

    def test_gain_requires_a_stable_control(self):
        for delta, ok in ((20, True), (21, False)):
            case = check.estimate(panels([delta] * 8), CASE)
            self.assertEqual(case["warm_saved_ns"], 10)
            self.assertTrue(case["speed"])
            self.assertEqual(case["qualified"], ok)
        for ties, ok in ((1, True), (2, False)):
            case = check.estimate(panels([0] * 8, ties), CASE)
            self.assertEqual(case["qualified"], ok)

    def test_panel_band_includes_endpoint(self):
        values = panels([0] * 5 + [100, 101, 101])
        self.assertEqual(next(check.controls(values, CASE)), ("ab", "a", 1, 6, True))
        self.assertIsNone(check.pressure(values[5, "ab"][CASE], "a"))
        self.assertTrue(check.pressure(values[6, "ab"][CASE], "a"))
        self.assertFalse(next(check.controls(panels([0] * 5 + [101] * 3), CASE))[-1])

    def test_missing_or_reversed_block(self):
        rows = example("ab")
        with self.assertRaisesRegex(ValueError, "number of clocks"):
            split(rows[:-1], CASE, "ab", 0, EXTRA, WORK)
        with self.assertRaisesRegex(ValueError, "slot 2"):
            split(rows, CASE, "ab", 1, EXTRA, WORK)

    def test_missing_records_and_invalid_digest(self):
        for bad in (FileNotFoundError("missing archive"), b"damaged"):
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch.object(Path, "read_bytes", side_effect=[bad]),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
                self.assertRaises(SystemExit) as raised,
            ):
                check.main(["--records", "."])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(
                "missing archive" if isinstance(bad, Exception) else "SHA-256 mismatch",
                err.getvalue(),
            )
            self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
