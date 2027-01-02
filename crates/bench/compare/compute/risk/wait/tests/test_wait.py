"""Offline allocation and review checks with tiny artificial data."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import Score
from measure import build, decode, prior, summarize, tune
from report import cells, effect, upper


class Tests(unittest.TestCase):
    def test_bound(self):
        self.assertAlmostEqual(upper(0, 1024), 1 - 0.0125 ** (1 / 1024))
        self.assertGreater(upper(1, 1024), 0.005)

    def test_one_severe_case_and_shift(self):
        ok = Score(*([0] * 14))._replace(reward=-199.99)
        bad = ok._replace(reward=-200.01)
        baseline = [ok] * (1024 * 6)
        fewer = baseline.copy()
        fewer[-1] = bad
        rows = list(cells(2, "Both", "Anchor", fewer, baseline))
        self.assertEqual(rows[5][10], 1)
        self.assertEqual(rows[5][-1], 0)
        self.assertTrue(all(row[-1] for row in rows[:5]))
        better = [
            ok._replace(reward=-199.0 + (i // 6) % 2) if i % 6 < 5 else v
            for i, v in enumerate(fewer)
        ]
        arms = {"Menu": baseline, "Ua": baseline, "Both": better}
        row = effect(2, "Both", "Ua", arms, rows)
        self.assertEqual(row[-3:], [0, 1, 0])

    def test_pricing(self):
        with TemporaryDirectory() as folder:
            exe = build(Path(folder), True)
            subprocess.run([exe, "--test-threads=1", "model::price"], check=True)
            with self.assertRaises(ValueError):
                prior.archive(Path(folder))

    def test_tiny_panels(self):
        with TemporaryDirectory() as folder:
            exe = build(Path(folder))
            raw = subprocess.check_output([exe, "123", "1", "select", "generate"])
            dev, _, _ = decode(raw, "development", 1)
            cfg, _ = tune(dev, dev)
            flipped = {
                (c, ("Fa" if name[:-1] == "F" else "F") + name[-1]): v
                for (c, name), v in dev.items()
            }
            self.assertEqual(tune(flipped, flipped)[0], cfg)
            cmd = [exe, "121", "2", cfg]
            y = subprocess.check_output([*cmd, "generate"])
            data, banks, _ = decode(y, "blind1", 2)
            self.assertEqual(y, subprocess.check_output([*cmd, "replay"], input=banks))
            with self.assertRaises(ValueError):
                decode(y.replace(b" 333 ", b" 332 ", 1), "blind1", 2)
            stream = y.splitlines()
            for i in range(len(stream) - 1, 0, -1):
                row = stream[i].split()
                if len(row) > 5 and row[5] == b"Check":
                    row[3] = b"999"
                    stream[i] = b" ".join(row)
                    break
            with self.assertRaisesRegex(ValueError, "probe ledger"):
                decode(b"\n".join(stream), "blind1", 2)
            out = summarize(data, data)["effects.tsv"]
            self.assertIn("interaction", out)
            self.assertEqual(sum("primary" in line for line in out.splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
