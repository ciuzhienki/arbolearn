"""Check the projected oracle and work accounting without archived records."""

import tempfile
import unittest
from pathlib import Path

import review


class Check(unittest.TestCase):
    def test_identity(self):
        original = b"result\tbits\n0\t1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11\t12\t13\t14\t15\t16\t17\n"
        digest = review.common(original)
        self.assertNotEqual(digest, review.common(original.replace(b"bits", b"zero")))
        for i in range(18):
            fields = original.splitlines()[1].split(b"\t")
            fields[i] = b"x"
            new = b"result\tbits\n" + b"\t".join(fields) + b"\n"
            self.assertEqual(
                digest == review.common(new), i in {7, 10, 11, 12, 15, 16, 17}
            )

    def test_wave(self):
        row = list(
            map(
                str, ("chain128", 128, 4, 256, 4, 1, 640, 132, 128, 1, 512, 129, 516, 1)
            )
        )
        self.assertEqual(review.workload("chain128", 4, row), (256, 1, 129))
        for index in (3, 7, 10, 11, 12):
            changed = row.copy()
            changed[index] = str(int(changed[index]) - 1)
            with self.assertRaises(ValueError):
                review.workload("chain128", 4, changed)

    def test_cycle(self):
        row = list(
            map(
                str,
                ("ring", 256, 4, 128, 4, 1, 1280, 518, 1280, 0, 1533, 257, 771, 256),
            )
        )
        self.assertEqual(review.workload("ring", 4, row), (128, 1, 257))
        row[10] = "1536"
        with self.assertRaises(ValueError):
            review.workload("ring", 4, row)

    def test_missing_or_malformed(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            with self.assertRaises(ValueError):
                review.records(folder)
            (folder / "native.tsv").write_bytes(b"partial")
            with self.assertRaises(ValueError):
                review.records(folder, fresh=True)


if __name__ == "__main__":
    unittest.main()
