"""Exercise decision, accounting, and registration boundaries on artificial inputs."""

import math
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import audit
import records
import review


def example(alarms, count=24):
    return records.Episode(
        bytes(2 * count),
        tuple(range(0, 2 * count, 2)),
        tuple(range(2, 2 + count)),
        bytes(alarms),
        10,
        1,
        2,
        tuple(range(11)),
    )


class Detection(unittest.TestCase):
    def test_probability_normalization(self):
        for m in (2, 3, 5, 17, 64):
            legal = list(range(m))
            freq, extra = divmod(2**64, m)
            totals = [0] * 17
            for a in legal:
                mass = Fraction(freq + int(a < extra), 2**64)
                for j, ratio in enumerate(audit.ratios(legal, set(), set(), 9, a)):
                    totals[j] += mass * ratio
            self.assertEqual(totals, [1] * 17)

    def test_hex_orientation(self):
        rows = set(range(0, 64, 8))
        cols = set(range(8))
        self.assertTrue(audit.won(rows, 0))
        self.assertFalse(audit.won(rows, 1))
        self.assertTrue(audit.won(cols, 1))
        self.assertFalse(audit.won(cols, 0))
        self.assertEqual(audit.near(0, True), {1, 8})

    def test_reserve_and_stopping(self):
        series = [[Fraction(x)] * 17 for x in (40, 40, 0)]
        alarms = list(audit.alarms(series))
        self.assertEqual(alarms[:3], [1, 2, 0])
        self.assertEqual(alarms[-2:], [2, 2])
        self.assertFalse(any(audit.alarms([[Fraction(1)] * 17] * 24)))

    def test_effort(self):
        row = example([0, 3] + [0] * 7 + [2, 1], 5)
        self.assertEqual(row.effort(1), (5, 3, 28, 0, 32, 1))
        self.assertEqual(row.effort(8), (10, 5, 0, 0, 0, 8))
        self.assertEqual(row.effort(9), (3, 2, 20, 0, 32, 9))
        self.assertEqual(row.effort(10), (1, 1, 0, 1, 1, 10))

    def test_deadline(self):
        for alarm, expected in (
            (0, "silent"),
            (4, "early"),
            (5, "by8"),
            (20, "by16"),
            (21, "late"),
        ):
            entry = review.measurements(example([alarm] + [0] * 10), 0, 4)
            self.assertEqual(entry[expected], 1)
            self.assertEqual(entry["by16"], int(4 < alarm <= 20))
        entry = review.measurements(example([0] * 11, 2), 0, 4)
        self.assertEqual((entry["games"], entry["short"], entry["by16"]), (1, 1, 0))


class Analysis(unittest.TestCase):
    def test_exact_inversion(self):
        for seq in ([6, 0, 2, -4] * 90, [6] * 400, [-6] * 40, [0] * 99 + [-6]):
            bound, reject = review.evidence(Counter(seq))
            for grid in (bound, bound + 1, -500, 50, 5000):
                product = math.prod(
                    1 + (Fraction(x, 6) - Fraction(grid, 10000)) / 2 for x in seq
                )
                self.assertEqual(reject(grid), product > 200)
            self.assertTrue(bound == -10000 or reject(bound))
            self.assertFalse(reject(bound + 1))

    def test_panel_conjunction(self):
        with patch.dict(records.PANELS, a=512, b=512):
            stats = {
                (p, g, k): ([0] * 512 if b < 0 else [6] * 512)
                for p in ("a", "b")
                for g in records.GAMES
                for k, b in review.TARGETS.items()
            }
            stats["b", "hex", "first"] = [0] * 512
            rows = [s.split() for s in review.compare(stats).splitlines()[1:]]
            self.assertEqual(len(rows), 10)
            self.assertEqual([r[:2] for r in rows if r[-1] == "0"], [["hex", "first"]])
            self.assertTrue(
                all(
                    r[5] == "upper" and float(r[6]) >= 0
                    for r in rows
                    if r[1] == "plain"
                )
            )

    def test_tie_costs_and_stream_pairing(self):
        report = review.Report()
        row = example([0] * 9 + [8, 0])
        rules = dict.fromkeys(review.DEVELOPED, row)
        with patch.dict(records.PANELS, tune=1, a=1, b=1):
            for g in range(2):
                report.group("tune", g, 1, 0, rules, None)
            with patch.object(report, "read", return_value=()):
                chosen, _ = report.tune(None, None)
            self.assertEqual(chosen, {"othello": 0, "hex": 0})
            self.assertEqual([r[2] for r in report.tune_work], [6, 54, 48] * 2)
            synthetic = [
                (g, 1, 0, {**rules, 0: row, 1: row, 8: row, 9: row}) for g in range(2)
            ]
            with patch.object(report, "read", return_value=synthetic):
                for p in ("a", "b"):
                    report.blind(None, None, p, chosen)
            self.assertEqual(report.stats["a", "hex", "rate"], [6])
            self.assertEqual(report.stats["b", "hex", "plain"], [-6])
            self.assertEqual(len(report.tables()["quality.tsv"].splitlines()), 81)


class Binding(unittest.TestCase):
    def test_strata_and_collisions(self):
        salt = {name: f"{i:02x}" * 32 for i, name in enumerate(records.PANELS)}
        with patch.dict(records.PANELS, tune=2, a=2, b=2):
            records.distinct(salt)
            jobs = next(records.groups(salt["tune"], "tune", 0))
            self.assertEqual([row[2] for row in jobs], list(range(2, 8)))
            self.assertEqual(len({row[3:] for row in jobs}), 1)
            for words in ((2**33, 2**33, 2**33), (2**33, 2**33 + 1, 318000000)):
                with (
                    patch.object(records, "stream", return_value=words),
                    self.assertRaises(ValueError),
                ):
                    records.distinct(salt)

    def test_locked_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for file in ("registration.json", "tune.txt.gz"):
                (path / file).write_bytes(b"fixture")
            records.lock(path, "0", True)
            records.lock(path, "0", False)
            with self.assertRaisesRegex(ValueError, "selected"):
                records.lock(path, "1", False)
            (path / "tune.txt.gz").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "frozen"):
                records.lock(path, "0", False)

    def test_malformed(self):
        job = (0, 3, 4, 0, 8, 2**44)
        head = " ".join(map(str, job))
        row = f"{head} 10 2 3 1309 0004 " + "00" * 11 + " 1" * 11
        self.assertEqual(records.parse(row, job).sizes, (4,))
        for malformed in (
            row.replace("0004 ", "0104 "),
            row.replace("0004 ", "0001 "),
            row.replace("10 2", "1 2"),
            row.replace(" 3 4 ", " 3 5 "),
            row[:-2],
            row[:-1] + "-1",
        ):
            with self.assertRaises(ValueError):
                records.parse(malformed, job)


if __name__ == "__main__":
    unittest.main()
