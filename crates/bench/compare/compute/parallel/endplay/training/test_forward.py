"""Exercise the independent reference with synthetic coefficients and score rows."""

import math
import struct
import unittest
from unittest.mock import Mock, patch

import forward


def row(index, text="0"):
    return ("\t".join(["X", "check", str(index), *([text] * 66)]) + "\n").encode(
        "ascii"
    )


class Spatial(unittest.TestCase):
    def test_input_channels_and_bit_order(self):
        grid = forward.encode((1 << 63) | 1, 1 << 11)
        self.assertEqual(len(grid), 128)
        self.assertEqual([i for i, x in enumerate(grid) if x], [0, 23, 126])
        for own, other in ((1 << 64, 0), (2, 2), (0, -1)):
            with self.assertRaises(ValueError):
                forward.encode(own, other)

    def test_kernel_orientation_and_padding(self):
        grid = [float(i + 1) for i in range(64)]
        # Top right of each patch. The last column must never wrap to column zero.
        out = forward.correlate(grid, 1, [(0, 0, 1, 0, 0, 0, 0, 0, 0)])
        self.assertEqual(out[:8], [0] * 8)
        self.assertEqual(out[8:16], [2, 3, 4, 5, 6, 7, 8, 0])
        self.assertEqual(out[62:], [56, 0])

    def test_sparse_network(self):
        raw = bytearray(1_675_776)

        def put(word, value):
            struct.pack_into("<f", raw, 4 * word, value)

        # At row 3, column 4 the two discs yield 2 + 3 in channel 7.
        put(7 * 18 + 2, 2)
        put(7 * 18 + 9 + 6, 3)
        put(8 * 18 + 2, -4)
        # The first skip adds half of -5. Both hidden and output negatives vanish.
        put(1152 + (11 * 64 + 7) * 9 + 4, 2)
        put(1152 + (12 * 64 + 7) * 9 + 4, -2)
        put(38016 + (7 * 64 + 11) * 9 + 4, -0.5)
        put(38016 + (7 * 64 + 12) * 9 + 4, 1)
        put(38016 + (5 * 64 + 11) * 9 + 4, -2)
        # The second skip adds half of 10, giving 7.5.
        put(74880 + (13 * 64 + 7) * 9 + 4, 2)
        put(111744 + (7 * 64 + 13) * 9 + 4, 2)
        feature = (3 * 8 + 4) * 64 + 7
        put(148608 + feature * 65, 1)
        put(148608 + feature * 65 + 17, -2)
        put(148608 + feature * 65 + 64, 0.5)
        put(148608 + (feature + 1) * 65 + 1, 1)
        put(148608 + (feature - 2) * 65 + 2, 1)
        put(414848 + feature, -0.125)
        expected = [0.0] * 65
        expected[0], expected[17], expected[64] = 7.5, -15.0, 3.75
        got = forward.predict(forward.parameters(raw), 1 << 21, 1 << 35)
        self.assertEqual(got, (*expected, math.tanh(-0.9375)))

    def test_parameter_checks(self):
        with self.assertRaisesRegex(ValueError, "size"):
            forward.parameters(bytes(1_675_775))
        with self.assertRaisesRegex(ValueError, "coefficient"):
            forward.parameters(bytes(1_675_772) + struct.pack("<f", math.inf))


class Scores(unittest.TestCase):
    def test_restore_rust_float(self):
        x, y = forward.decode(row(0, "0.1") + row(1, "-0.25"))
        self.assertEqual(x, (0.10000000149011612,) * 66)
        self.assertEqual(y, (-0.25,) * 66)

    def test_reject_incomplete_or_mixed_rows(self):
        a, b = row(0), row(1)
        for raw in (
            a,
            b + a,
            a + b + b,
            a + a,
            a + b.replace(b"check", b"other"),
            a + b.replace(b"X", b"R"),
            a + b[:-3] + b"\n",
            a + row(1, "NaN"),
            a + row(1, "inf"),
            a + row(1, "1.1"),
        ):
            with self.assertRaises(ValueError):
                forward.decode(raw)

    def test_errors_include_both_roots_pass_and_value(self):
        expected = [[0.0] * 66 for _ in range(2)]
        observed = [[0.0] * 66 for _ in range(2)]
        observed[0][65] = -0.125
        observed[1][64] = 0.75
        self.assertEqual(forward.errors(expected, observed), (0.75, 0.125))
        observed[0][23] = -0.875
        self.assertEqual(forward.errors(expected, observed), (0.875, 0.125))

    def test_strict_threshold(self):
        expected = [[0.0] * 66 for _ in range(2)]
        scores = Mock()
        scores.read_bytes.return_value = row(0) + row(1)
        args = Mock(scores=[scores])
        with (
            patch("argparse.ArgumentParser.parse_args", return_value=args),
            patch.object(forward, "reference", return_value=expected),
            patch("builtins.print"),
        ):
            expected[1][65] = math.nextafter(2e-5, 0)
            forward.main()
            expected[1][65] = 2e-5
            with self.assertRaisesRegex(ValueError, "maximum error"):
                forward.main()


if __name__ == "__main__":
    unittest.main()
