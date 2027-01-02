"""Exercise the decision boundaries without accessing timing data."""

import math
import struct
import unittest

import review


class Check(unittest.TestCase):
    def test_order_and_joint_bound(self):
        pairs = list(range(24, 0, -1))
        self.assertEqual(
            review.statistic(pairs), [12.5, 4, 21, 1, 24, 21.5, 15.5, 9.5, 3.5]
        )
        self.assertEqual(review.statistic(pairs[:12])[1:3], ["-", "-"])
        sides = 2 * sum(math.comb(24, k) for k in range(4))
        self.assertLess(144 * sides / 2**24, 0.04)
        with self.assertRaises(ValueError):
            review.statistic(pairs[:-1])

    def test_fixed_fields(self):
        a = b"result\tfacts\nmodel\tcount\t1\t2\t3\n"
        b = b"result\tfacts\nmodel\tcount\t2\t2\t4\n"
        self.assertEqual(review.deterministic(a), review.deterministic(b))
        for name in (b"facts", b"count"):
            self.assertNotEqual(
                review.deterministic(a), review.deterministic(b.replace(name, b"x"))
            )

    def test_gates(self):
        self.assertEqual(review.gate("service", 4096, 1.3, 1.2), ("gain", True))
        self.assertEqual(review.gate("lake8", 4, 3, 1.19), ("gain", False))
        self.assertEqual(review.gate("lake8", 4096, 1 / 1.05, 0.9), ("loss", True))
        self.assertEqual(review.gate("replace", 4, 1, 0.89), ("loss", False))
        self.assertEqual(review.gate("dense", 1, 0.95, 0.94), ("loss", False))
        self.assertEqual(review.gate("chain128", 1, 0.4, 0.3), ("-", True))

    def test_terminal_and_residual(self):
        bits = struct.pack(">d", -0.0).hex()
        values = (bits + "00") * 128 + "0" * 16 + "ff"
        row = ["result", "chain128", "1", "9876", bits, values]
        self.assertEqual(review.detail(row, "chain128", 1, -0.0), 9876)
        with self.assertRaises(ValueError):
            review.detail(row, "chain128", 1, 0.0)
        row[-1] = values[:-18] + bits + "ff"
        with self.assertRaises(ValueError):
            review.detail(row, "chain128", 1, -0.0)

    def test_final_check_is_charged(self):
        fields = [
            "ring",
            "256",
            "4",
            "1",
            "4",
            "1",
            "1280",
            "518",
            "1280",
            "0",
            "5000",
            "100",
            "4120",
            "256",
        ]
        self.assertEqual(review.work("ring", 4, fields), (1, 1, 5100, 1))
        fields[7] = "516"
        with self.assertRaises(ValueError):
            review.work("ring", 4, fields)


if __name__ == "__main__":
    unittest.main()
