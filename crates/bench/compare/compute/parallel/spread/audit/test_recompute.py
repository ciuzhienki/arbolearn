"""Synthetic checks for the independent timing audit."""

import unittest
from fractions import Fraction
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import recompute as r


def block():
    yield r.HEADER
    for name, shape in r.CASES.items():
        n = shape[0]
        for task in r.PATHS:
            if name == "Short" and task not in ("play", "fresh"):
                continue
            for i, arm in enumerate(r.ARMS + r.ARMS[::-1]):
                width = 64 if arm in (63, 64) else 32
                grid = (n - 1) // (64 if width == 64 else arm or 1) + 1
                calls = 1 if name == "Short" else r.CALLS[task]
                yield [
                    f"00-{name}",
                    task,
                    i,
                    arm,
                    1 + i,
                    calls,
                    n,
                    1,
                    grid,
                    width,
                    n + 1,
                    "1234567890abcdef",
                    0 if name == "Short" else 16,
                    n,
                    n,
                ]


def parse(lines):
    f = StringIO("\n".join("\t".join(map(str, row)) for row in lines))
    return r.read(f, 1)


class AuditTests(unittest.TestCase):
    def test_mirrored_pairs(self):
        rows = list(block())
        parsed = parse(rows)
        self.assertEqual(len(parsed), 57)
        self.assertEqual(set(parsed[0, "Short", "fresh"].values()), {13})
        self.assertNotIn((0, "Short", "value"), parsed)
        for i, value in [(2, 1), (3, 0), (4, 0), (11, "0000000000000000")]:
            with self.subTest(column=i), self.assertRaises(ValueError):
                bad = [list(x) for x in rows]
                bad[1][i] = value
                parse(bad)
        for bad in (rows[:-1], rows + rows[1:2]):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_strict_product(self):
        # The two cases print the same ratio in binary64.
        unit = 1 << 57
        ratios = [Fraction(9, 10) ** 4] * 24
        ratios[0] *= Fraction(9 * unit - 1, 9 * unit)
        self.assertEqual(float(ratios[0]), float(ratios[1]))
        result = r.summary(ratios, 4, Fraction(9, 10))
        self.assertEqual(result[0], 1)

    def test_order_statistics(self):
        data = [Fraction(i**4) for i in range(24, 0, -1)]
        wins, *summary = r.summary(data, 4, Fraction(3))
        self.assertEqual(wins, 2)
        self.assertEqual(summary, [1, 7, 12.5, 18, 24])

    def test_holm(self):
        # Equal raw probabilities share the earlier, larger correction.
        p = [Fraction(i, 1000) for i in [2, 1, 1, 2]] + [Fraction(1)] * 16
        self.assertEqual(
            r.adjust(p), [Fraction(i, 1000) for i in (36, 20, 20, 36)] + [1] * 16
        )
        self.assertEqual(r.tail(24), Fraction(1, 1 << 24))
        self.assertEqual(r.tail(0), 1)

    def test_validation_product(self):
        data = {}
        for i in range(3):
            for name in r.CASES:
                data[i, name, "play"] = {64: 10, 63: 1, 0: 1, 32: 10, 8: 10, 4: 10}
        self.assertEqual(r.choose(data, "play"), 64)
        # Both arms have a smaller product and larger sum than the reference.
        for arm in (4, 8):
            data[0, "Piles", "play"][arm] = 1
            data[2, "Short", "play"][arm] = 50
        self.assertEqual(r.choose(data, "play"), 8)

    def test_guard_and_fixed(self):
        data = {
            (b, c, "play"): {
                64: 100,
                63: 200,
                8: 50,
                0: 100 * (b + 1 if c == "Short" else 1),
            }
            for b in range(24)
            for c in r.CASES
        }
        main, guard = r.per_task("a", "play", data, 8)
        self.assertEqual(main[-4:], guard[-4:])
        self.assertEqual(main[-4:-1], [2, 17, "8"])
        self.assertAlmostEqual(main[-1], 12 ** (1 / 12) + 13 ** (1 / 12))

    def test_complete_table(self):
        header, *body = ["\t".join(map(str, row)) for row in block()]
        one = "\n".join(body) + "\n"

        def section(n):
            return StringIO(
                header
                + "\n"
                + "".join(one.replace("00-", f"{b:02d}-") for b in range(n))
            )

        expected = ["\t".join(r.COLUMNS)]
        for panel in ("a", "b"):
            for task in ("play", "labels", "value", "rank", "fresh"):
                for name, limit, wins, p, adj in (
                    ("main", "0.90", 0, 1, 1),
                    ("guard", "1.08", 24, 2**-24, 20 * 2**-24),
                ):
                    expected.append(
                        "\t".join(
                            [
                                panel,
                                task,
                                name,
                                limit,
                                str(wins),
                                f"{p:.10g}",
                                f"{adj:.10g}",
                                *(["1"] * 7),
                                "64",
                                "1",
                            ]
                        )
                    )
        table = "\n".join(expected)
        with patch.object(Path, "open", side_effect=map(section, [3, 24, 24])):
            r.audit(Path("example"), table)
        broken = table.replace("0.90", "0.91", 1)
        with (
            patch.object(Path, "open", side_effect=map(section, [3, 24, 24])),
            self.assertRaises(ValueError),
        ):
            r.audit(Path("example"), broken)


if __name__ == "__main__":
    unittest.main()
