"""Offline checks of the two-price rule, the reader, and the paired comparison."""

import gzip
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import prefix as p
import review as r


def slot(i, u, q, label, sign=1, base=0):
    return p.Slot(i, i, F(base), F(1), F(u), F(q), sign, label)


def risk(gap, rho, noise=1):
    """Sum over the latent gap and two error signs, with true value zero."""
    sample = []
    for missing, u, x in product((0, 1), (-1, 1), (-1, 1)):
        weight = F(1 + rho * u * x, 8)
        q = noise * x - missing * gap
        sample.append((weight, slot(0, u, q, 0)))

    def optimal(side, offset=0):
        xs = [
            (w, s.u, s.q - s.u + offset)
            for w, s in sample
            if side is None or s.direction == side
        ]
        square = sum(w * d * d for w, _, d in xs)
        return -sum(w * u * d for w, u, d in xs) / square if square else F(0)

    a = optimal(None)
    b = optimal(None, F(gap, 2))
    plus, minus = optimal(1), optimal(-1)
    out = [F(0)] * 5
    for w, s in sample:
        d = s.q - s.u
        values = (
            s.estimate(r.T),
            s.estimate(r.P),
            s.u + a * d,
            s.u + b * (d + F(gap, 2)),
            s.u + (plus if d > 0 else minus) * d,
        )
        for i, x in enumerate(values):
            out[i] += w * x * x
    return tuple(out)


class TestReview(unittest.TestCase):
    def test_small_law(self):
        for gap, rho in product((2, 3, 4, 6), (F(-1), F(-1, 3), F(0), F(1, 2), F(1))):
            d = 1 - rho
            risk_p = 1 - d / 8
            self.assertEqual(
                risk(gap, rho),
                (
                    1 - d / 2 + F(gap**2, 8),
                    risk_p,
                    1 - d**2 / (2 * d + F(gap**2, 2)),
                    1 - d**2 / (2 * d + F(gap**2, 4)),
                    risk_p - 9 * d**2 / (24 * d + 8 * gap**2),
                ),
            )
        self.assertEqual(risk(0, 0)[:2], (F(1, 2), F(3, 4)))
        self.assertEqual(risk(4, 0, 2)[1], F(17, 16))

    def test_orientation(self):
        for u, q, sign in product(range(-2, 3), range(-2, 3), (-1, 1)):
            row = slot(0, u, q, 0, sign)
            t = row.estimate(r.T)
            better = max if sign == 1 else min
            self.assertEqual(t, F(u + q, 2))
            self.assertEqual(row.estimate(r.P), better(u, t))
            self.assertEqual(row.estimate(r.READS["K"]), better(u, q))
        edges = {0, 3, 12, 1, 2, 4, 5, 6}
        desc = f"D|7|{p.mask(edges)}|0|0,0|" + ",".join(
            f"{i}:4" for i in range(24) if i not in edges
        )
        _, signs = p.labels("D", 7, desc)
        self.assertEqual((signs[13], signs[23]), (1, -1))

    def test_better_estimates_can_exclude_the_best(self):
        seats = [slot(i, -1, -1, -1) for i in range(3)]
        seats += [slot(3, -2, -4, 0, base=-4), slot(4, -1, -7, -1, base=-4)]
        seats.extend(slot(i, -9, -9, -9) for i in range(5, 8))
        for s in seats:
            self.assertLessEqual(
                abs(s.estimate(r.P) - s.label), abs(s.estimate(r.T) - s.label)
            )
        self.assertEqual(r.shortlist(seats, r.T), 0b01111)
        self.assertEqual(r.shortlist(seats, r.P), 0b10111)

    def test_slot_and_action_masks(self):
        row = [
            "S",
            "T16",
            "15",
            "-",
            "32",
            "33",
            "32",
            "1",
            "0",
            "65535",
            "65535",
            "4",
            "",
            "1",
            "0",
        ]
        visits = [4] * 4 + [2] * 4 + [1] * 8
        counts = "".join(f",{15 - i}:{v}" for i, v in enumerate(visits))
        quotes = "".join(
            f"|{i}:{n}:0:3ff0000000000000:0:0:0" for n in (1, 2) for i in range(16 // n)
        )
        row[12] = "0:61440:24" + counts + "/16:255/24:15" + quotes
        self.assertEqual(p.prefix(row, dict.fromkeys(range(16), 0))[-1], 15)
        row[12] = row[12].replace("61440", "15")
        with self.assertRaisesRegex(ValueError, "action leaders"):
            p.prefix(row, dict.fromkeys(range(16), 0))
        self.assertEqual(p.best({0: F(1), 1: 1 + F(1, 2**60)}, 1), [1])

    def test_folds_and_ties(self):
        data = []
        for i in range(32):
            target = r.T if i % 2 == 0 else r.P
            losses = {m: int(m != target) for m in r.GRID}
            for a, b in product(range(2), repeat=2):
                data.append(r.Decision(i, a, b, [], 1, {}, losses, 0, 0, 0))
        self.assertEqual(r.select(data, 0)["two"], r.P)
        self.assertEqual(r.select(data, 1)["two"], r.T)
        tied = [replace(x, loss=dict.fromkeys(r.GRID, 0)) for x in data]
        self.assertEqual(r.select(tied, 0)["two"], r.T)
        self.assertEqual(r.normalized(0, 0), 0)

    def test_archive_required(self):
        p.plan()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "expected search"):
                list(p.records(folder, False))
            for name in p.FILES:
                (folder / name).write_bytes(gzip.compress(b"E 1\n"))
            with self.assertRaisesRegex(ValueError, "archive mismatch"):
                list(p.records(folder, False))
            with self.assertRaisesRegex(ValueError, "decision mismatch"):
                list(p.records(folder, True))

    def test_fresh_clocks_only(self):
        row = "S T16 15 - 32 33 32 1 0 65535 65535 4 evidence"
        self.assertEqual(p.stable([row + " 1 4"]), p.stable([row + " 8 2"]))
        self.assertNotEqual(
            p.stable([row + " 1 4"]), p.stable([row.replace("33", "32") + " 1 4"])
        )
        with self.assertRaisesRegex(ValueError, "invalid clock"):
            p.stable([row + " 1"])


if __name__ == "__main__":
    unittest.main()
