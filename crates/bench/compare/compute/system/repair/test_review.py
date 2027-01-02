"""Exercise paired tests and the checkpoint boundary without any measurements."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import compare
import read
import review
import run


def synthetic():
    """Make one forced-exposure control with four transitions per update."""
    zero = "00000000"
    row = zero * 4
    digest = " ".join(str(i) * 64 for i in range(4))
    rows = ["S 5 control", f"D {'b' * 16} {'c' * 16} {'2' * 64}"]
    for i in range(4):
        rows.extend([f"R {i} 10 128 {read.SYNC} 10", f"L {zero * 64}"])
        if i in (2, 3):
            rows.extend(f"Y {step} {row}" for step in range(1, 65))
        rows.extend([f"H cut {digest}", f"H end {digest}"])
        if i != 1:
            rows.extend(
                [f"J 1 4 {zero * 33}", f"H restored {digest}", f"H resumed {digest}"]
            )
    rows.extend(f"W {step} {row} {row} {row}" for step in range(1, 65))
    rows.extend(["V 12", "E 100"])
    return "\n".join(rows)


class Repair(unittest.TestCase):
    def test_multiplicity(self):
        self.assertEqual(compare.exact(0, 0), 1.0)
        self.assertEqual(compare.exact(7, 0), 0.0625)
        self.assertEqual(compare.exact(0, 8), 0.03125)
        self.assertEqual(compare.exact(9, 1), 88 / 1024)
        self.assertAlmostEqual(compare.upper(0, cells=4), 1 - (0.05 / 4) ** (1 / 32))
        with self.assertRaises(ValueError):
            compare.exact(9, -1)

    def test_valid_and_broken_recovery(self):
        def parse(data):
            return read.case(iter(data.splitlines()), "D", "5", 0, "control")

        data = synthetic()
        instance = parse(data)
        self.assertEqual(len(instance.witness), 64)
        self.assertEqual(compare.cost([instance])[:6], [1, 64, 64, 33, 0, 0])
        for marker, bad in [
            ("H resumed 0", "H resumed 1"),
            ("H restored 0", "H restored 1"),
            ("J 1 4 0", "J 1 4 3"),
            ("W 64 ", "W 65 "),
            ("W 1 0", "W 1 3"),
            ("Y 31 ", "Y 32 "),
            ("E 100", "E 1"),
            ("L 00000000", "L 7f800000"),
            ("R 2 ", "R 3 "),
            (read.SYNC, "0" * 16),
        ]:
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                parse(data.replace(marker, bad, 1))

    def test_first_label_and_first_loss_are_separate(self):
        def parse():
            return read.case(iter(synthetic().splitlines()), "D", "5", 0, "control")

        a, b = parse(), parse()
        z = "00000000"
        y = "3f800000"
        b.arms[2].labels[7] = (z, y, z, z)
        a.witness[7] = (z, z, y, y)
        b.witness[7] = (y, y, y, y)
        b.arms[0].loss = (z,) * 9 + (y,) + (z,) * 54
        summary, examples = compare.first([(a, b)])
        self.assertEqual(summary, [1, 1, 1, 0, 1, 1, 0, 1.0])
        self.assertEqual(examples[0][2:4], [7, 10])
        b.masks = (15,) * 64
        with self.assertRaisesRegex(ValueError, "masks"):
            compare.primary([(a, b)], "D")

    def test_gate_requires_both_panels(self):
        class Event:
            def __init__(self, panel, failed):
                self.panel = panel
                self.witness = {}
                native = SimpleNamespace(outcome=lambda: failed)
                guard = SimpleNamespace(outcome=lambda: False)
                self.arms = [native, native, native, guard]

            def matched(self, other):
                read.require(self.panel == other.panel, "panel")

        for first, second, expected in [(8, 0, "unresolved"), (4, 4, "supported")]:
            pairs = [
                (Event(p, i < n), Event(p, False))
                for p, n in zip("AB", [first, second], strict=True)
                for i in range(16)
            ]
            self.assertEqual(compare.primary(pairs, "AB")[-1], expected)

    def test_cost_per_optimizer_update(self):
        cases = [
            SimpleNamespace(
                times=[6400, 6400, 9600, 8000],
                offset=i % 16,
                task="lake",
                seed=str(i),
                panel="A" if i < 16 else "B",
            )
            for i in range(32)
        ]
        result = compare.paired_time(cases, 3, True)
        self.assertEqual(result[1:3], [100, 125])
        self.assertEqual(result[9], 1.25)
        self.assertAlmostEqual(result[-1], 5 / 6)

    def test_host_receives_digests(self):
        data = run.compact(b"H cut 00 01 02 03\n")
        digests = [hashlib.sha256(bytes([i])).hexdigest() for i in range(4)]
        self.assertEqual(data.decode().splitlines()[0].split()[2:], digests)
        with self.assertRaises(ValueError):
            run.compact(b"H cut 00 01 02\n")
        self.assertEqual([len(x) for x in run.groups().values()], [1, 1, 16, 16])

    def test_reject_incomplete_archive(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "records"
            with self.assertRaisesRegex(ValueError, "missing"):
                review.review(folder)
            folder.mkdir()
            files = [
                folder / f"{arch}-{p}.txt" for arch in run.ARCHES for p in run.PANELS
            ]
            for f in files[:-1]:
                f.write_text("truncated")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review.review(folder)
            files[-1].write_text("truncated")
            with self.assertRaisesRegex(ValueError, "changed"):
                review.review(folder)


if __name__ == "__main__":
    unittest.main()
