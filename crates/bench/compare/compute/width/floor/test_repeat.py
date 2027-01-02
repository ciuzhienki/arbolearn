"""Check the replay boundary without any recorded trials."""

import unittest

import repeat
import review


def replace(table, key, value, panel=None):
    header, *rows = table.splitlines()
    index = header.split("\t").index(key)
    at = next(
        i for i, row in enumerate(rows) if not panel or row.startswith(panel + "\t")
    )
    fields = rows[at].split("\t")
    fields[index] = value
    rows[at] = "\t".join(fields)
    return "\n".join([header, *rows]) + "\n"


class FreshReplay(unittest.TestCase):
    def setUp(self):
        self.tables = {name: (review.HERE / name).read_text() for name in repeat.CLOCKS}

    def test_only_timing_can_change(self):
        for name, fields in (
            ("costs.tsv", ("mean_us", "median_us", "shared_fit_us")),
            ("paired.tsv", ("delta_us", "lo_us", "hi_us", "faster")),
        ):
            for key in fields:
                self.tables[name] = replace(self.tables[name], key, "1234567")
        repeat.check(self.tables)

    def test_changes_to_fixed_work_and_decisions_fail(self):
        for name, key in (
            ("costs.tsv", "shared_draws"),
            ("costs.tsv", "rows"),
            ("paired.tsv", "action"),
            ("paired.tsv", "delta"),
            ("tests.tsv", "severe"),
        ):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "changed results"),
            ):
                repeat.check(
                    {**self.tables, name: replace(self.tables[name], key, "1234567")}
                )

    def test_incomplete_records_fail(self):
        with self.assertRaises(ValueError):
            repeat.stable("costs.tsv", "mean_us\tmedian_us\tshared_fit_us\n1\t2\n")
        del self.tables["tests.tsv"]
        with self.assertRaises(ValueError):
            repeat.check(self.tables)

    def test_joint_rule(self):
        table = self.tables["tests.tsv"]
        self.assertTrue(repeat.passed(table))
        for key in ("upper", "adj_p", "adj_drop_p"):
            self.assertFalse(repeat.passed(replace(table, key, "0.05", "both")))
        self.assertFalse(repeat.passed(replace(table, "direction", "0", "blind-b")))

    def test_large_discordant_count(self):
        a = [True] * 512 + [False] * 513
        self.assertEqual(review.discordance(a, [not x for x in a]), (512, 513, 0.5))


if __name__ == "__main__":
    unittest.main()
