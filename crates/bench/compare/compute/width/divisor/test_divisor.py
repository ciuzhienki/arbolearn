"""Offline checks of the paired analysis without archive access."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import decode
import design
import report
import review


def sample(task, index, change):
    unit = design.Unit(task, index, index, 28, bytes(16), 0)
    plays = {
        job: decode.Result(
            int(change and job[-1].startswith("W")), 1, 1, 1, 3, 1, 1, 10
        )
        for job in unit.jobs()
    }
    return decode.Outcome(unit, {0: -1, 1: 0}, plays, 1, 2, 3)


class DivisorTests(unittest.TestCase):
    def test_schedule(self):
        occupied = set()
        a = design.schedule(bytes(16), 5, occupied)
        b = design.schedule(bytes(16), 5, occupied)
        self.assertEqual(10, len(occupied))
        self.assertEqual([6, 3, 3, 3], list(map(len, a)))
        self.assertNotEqual(a[0][1].seed, b[0][1].seed)
        self.assertEqual(a[0][1].play, b[0][1].play)
        self.assertEqual(len(design.script(a[0]).splitlines()), 6 * 106)
        with self.assertRaises(ValueError):
            design.checked("unknown", "")

    def test_game(self):
        board = f"G|0||{(1 << 28) | (1 << 35):x}|{(1 << 27) | (1 << 36):x}|"
        labels = dict.fromkeys((19, 26, 37, 44))
        weak, strong = decode.game_choices(board, labels, 1)
        self.assertIn(weak, labels)
        self.assertEqual(weak, strong)
        with self.assertRaisesRegex(ValueError, "board support"):
            decode.game_choices(board, {19: 1}, 1)

    def test_wire(self):
        unit = design.Unit("J", 0, 77, 32, bytes(16), 0)
        rows = ["B\tJ\t0\t77\t32\t1"]
        for p, r, b, m in unit.jobs():
            if m == "Z":
                out = ((2, 4)[p], 0, 1, 0, 0, 0, 0, 7)
            else:
                mask = (1 << min(int(m[1:]), 12)) - 1
                out = (0, 1, 1, 48 if r else 12, mask, 1, 1, 5)
            rows.append("\t".join(map(str, ("P", p, r, b, m, *out))))
        desc, _ = decode.schedule._answers(77)
        rows.append(f"E\t12\t1\t{desc}\t2\n")
        raw = "\n".join(rows).encode()
        seen = set()
        _, digest = decode.decode([unit], raw, seen)
        _, again = decode.decode([unit], raw.replace(b"\t7\n", b"\t8\n"), set())
        self.assertEqual(again, digest)
        with self.assertRaisesRegex(ValueError, "repeated task"):
            decode.decode([unit], raw, seen)
        for bad in (
            raw[:-1],
            raw + b"\n",
            raw.replace(b"Z\t2\t", b"Z\t4\t"),
            raw.replace(b"\t4095\t", b"\t4094\t", 1),
        ):
            with self.assertRaises(ValueError):
                decode.decode([unit], bad, set())

    def test_statistics(self):
        data = {t: [sample(t, i, i) for i in range(2)] for t in design.TASKS}
        part, counts, low, high = report.paired(data["G"], "W16", "T16", 0, 1)
        self.assertAlmostEqual(part.se, 0.5)
        self.assertEqual((part.units, part.gain), ((0, 1), 0.5))
        self.assertEqual(counts[2:5], (2, 16, 0.25))
        self.assertEqual((low[0], high[0]), (0.0, 0.5))
        with (
            patch.dict(report.SIZES, {"selection": 2, "screen": 2}),
            patch.object(report.schedule, "wspt", return_value=(0, {0: -2, 1: -1})),
        ):
            r = report.Report()
            r.inspect("selection", data)
            self.assertEqual(r.choices["G"][0]["fixed"], "T16")
            r.inspect("screen", data)
            self.assertEqual(r.routes, (False, False))
            for table in r.export().values():
                self.assertEqual(
                    len({len(line.split(b"\t")) for line in table.splitlines()}), 1
                )
            with self.assertRaises(ValueError):
                r.inspect("selection", data)

    def test_gates(self):
        x = report.Difference((0.04, 0.05), 1.0, 1.0, 0.9, 0.0, 0.02)

        def check(z):
            return report.checks([z] * 3, z, [z] * 2)

        self.assertEqual(check(x), (True, True, True))
        self.assertEqual(check(replace(x, harm=0.051)), (False, False, False))
        self.assertEqual(check(replace(x, time=1.0)), (True, True, False))
        self.assertEqual(check(replace(x, units=(0.0, 0.0))), (True, False, True))

    def test_inventory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                review.inventory(root, ["first"])
            (root / "first").write_bytes(b"abc")
            self.assertEqual(
                review.inventory(root, ["first"]),
                review.checksums({"first": design.sha(b"abc")}),
            )


if __name__ == "__main__":
    unittest.main()
