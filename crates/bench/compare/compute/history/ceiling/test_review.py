"""Check the envelope reader without empirical data."""

import io
import tempfile
import unittest
from pathlib import Path

import review as r


class TestReview(unittest.TestCase):
    def test_required_records(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "missing panel"):
                r.read(Path(d), False)
            (Path(d) / "a.bin.gz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "archive mismatch"):
                r.read(Path(d), False)

    def test_bad_actions(self):
        for data in (bytes(41), bytes([3]) * 42):
            with self.assertRaisesRegex(ValueError, "invalid policy"):
                r.policies(io.BytesIO(data), 6)

    def test_backward_values(self):
        model = [(float(i // 3 == 5), 1.0) for i in range(18)]
        value, pi = r.solve(model)
        self.assertEqual(pi, bytes(6))
        self.assertAlmostEqual(value, 1 + 2 * 0.95 + 2 * 0.95**2)
        self.assertAlmostEqual(r.solve(model, bytes([2]) * 6)[0], value)

    def test_interpolation_and_choice(self):
        samples = [(float(i // 18), 0.0) for i in range(90)]
        grid = list(r.interpolate(samples, 2))
        self.assertEqual((grid[0][0][0], grid[-1][0][0]), (2 + 1 / 32, 3 - 1 / 32))
        model = [(float(i % 3), 0.0) for i in range(90)]
        policies = [bytes([int(i in (2, 19))]) * 96 for i in range(21)]
        ta, all_grids, direct = r.rank(model, 1, policies)
        self.assertEqual((ta, all_grids), (5, 2))
        self.assertEqual(direct, bytes([2]) * 96)
        self.assertEqual(r.choose([1.0, 1.0 + 1e-12]), 0)
        self.assertEqual(r.choose([1.0, 1.0], 1), 1)


if __name__ == "__main__":
    unittest.main()
