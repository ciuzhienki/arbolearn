"""Test exact request accounting with public example positions and artificial clocks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import solution as s

# The first pair has four empty squares. The second pair has eight.
A = (2206471832593285248, 7016899654501481343, 0, 0)
B = (9364383288547801724, 8505618557873227137, 0, 0)
C = (18410980159413829632, 35199864826437407, 0, 0)
D = (4638938566115740870, 12330624829816287248, 0, 0)
POSITIONS = [A, B] * 32 + [C, D] * 32
LABELS = {
    A: {10: -1, 63: 0},
    B: {1: 1, 23: 1, 48: 1, 59: 1},
    C: {22: -1, 40: -1, 49: 1},
    D: {3: -1, 5: -1, 8: -1, 9: -1, 58: -1, 60: -1},
}
ANSWERS = {A: "63:0:2", B: "1:1:1", C: "49:1:3", D: "3:-1:6"}


def fake(folder):
    first = [(1, 0), (1, 64), (32, 0), (32, 64)]
    warm = [(1, i * 4) for i in range(32)] + [(32, i * 32) for i in range(4)]
    jobs = []
    for i in range(6):
        lines = [f"P {i}"]
        for phase, group in (("first", first), ("warm", warm)):
            for n, start in group[:: (-1) ** i]:
                answers = " ".join(ANSWERS[p] for p in POSITIONS[start : start + n])
                lines.append(f"Q {phase} {n} {start} {100 * (i + 1)} {answers}")
        if i == 5:
            lines.append("L 500")
            for index, p in enumerate(POSITIONS):
                fields = [str(v) for v in p] + [
                    f"{a}:{v}" for a, v in LABELS[p].items()
                ]
                lines.append(f"V {index} " + " ".join(fields))
        data = ("\n".join(lines) + "\n").encode("ascii")
        (folder / f"p{i}.txt").write_bytes(data)
        jobs.append(
            {
                "start": 50000 * i,
                "end": 50000 * (i + 1),
                "cpu_ns": 48000,
                "sha256": s.sha(data),
            }
        )
    (folder / "runtime.json").write_text(json.dumps({"jobs": jobs, "binary": "f" * 64}))


class ExactTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        fake(self.folder)

    def check(self):
        return s.check(self.folder, POSITIONS, lambda p: set(LABELS[p]))

    def test_all(self):
        labels, rows = self.check()
        self.assertEqual(labels, [LABELS[p] for p in POSITIONS])
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["requests"] for r in rows), 240)
        self.assertEqual(sum(r["roots"] for r in rows), 1356)
        for r in rows:
            self.assertEqual(r["hits"], r["roots"])
            self.assertEqual(
                (r["mean_ns"], r["median_ns"], r["p95_ns"]), (350, 350, 600)
            )
        self.assertEqual((rows[1]["requests"], rows[1]["draws"]), (96, 96))
        self.assertEqual((rows[5]["actions"], rows[5]["legal"]), (576, 1152))
        self.assertEqual((rows[-1]["wins"], rows[-1]["losses"]), (192, 192))

    def test_mutations(self):
        for i, key, wrong in [
            (0, b"63:0:2", b"63:0:1"),
            (0, b"1:1:1", b"23:1:2"),
            (2, b"Q first 1 0", b"Q first 1 4"),
            (5, b"10:-1 63:0", b"10:-1"),
            (5, b"L 500", b"L 50000"),
        ]:
            with self.subTest(change=wrong):
                fake(self.folder)
                record = self.folder / f"p{i}.txt"
                original = record.read_bytes()
                self.assertIn(key, original)
                changed = original.replace(key, wrong, 1)
                record.write_bytes(changed)
                file = self.folder / "runtime.json"
                meta = json.loads(file.read_text())
                meta["jobs"][i]["sha256"] = s.sha(changed)
                file.write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    self.check()

    def test_previous_pass(self):
        other = [(*A[:3], 1), *POSITIONS[1:]]
        with self.assertRaisesRegex(ValueError, "invalid position"):
            s.check(self.folder, other, lambda p: set(LABELS[p]))

    def test_incomplete(self):
        (self.folder / "p4.txt").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check()


if __name__ == "__main__":
    unittest.main()
