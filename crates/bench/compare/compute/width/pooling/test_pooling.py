"""Small offline checks of the pooling method and record reader."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import audit
import judge
import ledger


class Checks(unittest.TestCase):
    def test_logs(self):
        for split in (ledger.BLOCKS[:3], ledger.BLOCKS[3:5], ledger.BLOCKS[5:]):
            self.assertEqual(
                [x for i, j in split for x in range(i, j)], list(range(48))
            )
        for label in ledger.panels.PANELS:
            jobs = [job for w in range(2) for job in ledger.jobs(label, "abcd", w)]
            self.assertEqual(len(jobs), len(set(jobs)))
            self.assertEqual(
                any(job[0] == "linear" for job in jobs), label.startswith("blind")
            )
            self.assertEqual(len(jobs), 512 if label.startswith("blind") else 96)

    def test_moments(self):
        self.assertEqual(ledger.ls([(1.0, 0.0, 2.0), (0.0, 1.0, 1.0)]), (2.0, 1.0, 0))
        self.assertEqual(ledger.ls([(0.0, 0.0, 3.0)])[2], 1)
        self.assertEqual(ledger.ls([(1.0, 1.0, 1.2)] * 16)[2], 1)
        refs, fits, rows = ledger.linear(13)
        self.assertEqual((len(refs), len(fits)), (8, 6))
        self.assertNotEqual(rows["Pool"], rows["Short"])
        self.assertEqual(
            rows["Mean"][2],
            [(a + b) * 0.5 for a, b in zip(rows["q"][2], rows["r"][2], strict=True)],
        )
        self.assertEqual(rows, ledger.linear(13)[2])
        self.assertNotEqual(rows, ledger.linear(14)[2])

    def test_charges(self):
        result = ledger.search("2,1,3,7,1,2,1,2,1", [1, 2, 0], 3, 4)
        self.assertEqual(result[2]["tried"], 3)
        for row in ("1,1,3,7,0,2,1,2,1", "1,1,3,6,1,2,1,2,1", "2,1,2,7,1,2,1,3,0"):
            with self.assertRaises(ValueError):
                ledger.search(row, [1, 2, 0], 3, 4)
        c = ledger.Counter(infer_ns=800, sample_ns=200, graph_ns=100, scan_ns=400)
        self.assertEqual(judge.total(c, 1), 400)
        self.assertEqual(judge.total(c), 1100)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            ledger.pool(io.StringIO("P lake8 0 1 10176 1\n"), "lake8", 0, 1, "dev")
        with self.assertRaises(ValueError):
            ledger.row("0,1,2", 3, [0, 2, 2])
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            audit.audit(Path(tmp))

    def test_limits(self):
        self.assertAlmostEqual(judge.risk(0, 256), 1 - judge.ALPHA ** (1 / 256))
        self.assertAlmostEqual(
            judge.probability(judge.critical(256), 255), 2 * judge.ALPHA
        )
        self.assertEqual(judge.risk(256, 256), 1.0)
        with self.assertRaises(ValueError):
            judge.selection({}, {})


if __name__ == "__main__":
    unittest.main()
