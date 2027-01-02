# usage: python3 -BS test_ties.py
"""Exercise exact comparison without an archive or a native worker."""

import unittest

import audit
import ties


class IntegerWindow(unittest.TestCase):
    def test_integer_boundary_keeps_the_whole_suffix(self):
        def make(n):
            return [[1, 0]] * n + [[0, 1]] * (66 - n)

        points = [make(n) for n in (0, 23, 10, 31, 12, 12, 12, 12, 12)]
        actual, diagnostics = audit.schedules(points)
        corrected = ties.exact(points)
        self.assertEqual(diagnostics[1:], (1, 1))
        self.assertEqual(actual["stable"][-1][1], 5)
        self.assertEqual(corrected[-1][1], 6)
        self.assertEqual(corrected[3], [1, 1])

    def test_only_an_identical_suffix_can_replace_the_secondary_result(self):
        traces = {"stable": {"trace": [[1, 1]]}, "exchange_stable": {"trace": [[1, 4]]}}
        source = {"cliff": {"trials": {"ranking": [[{"averages": traces}]]}}}
        change = ties.Change("cliff", "ranking", 768, 0, "stable", [[1, 4]])
        self.assertIs(ties.available(change, source), traces["exchange_stable"])
        traces["exchange_stable"]["trace"][-1][1] = 6
        self.assertIsNone(ties.available(change, source))
        with self.assertRaisesRegex(ValueError, "coverage"):
            ties.recover([change], source, {}, {})

    def test_identity_receipt_binds_every_unchanged_number(self):
        a = {"mean": 0.5, "values": [1, -0.0]}
        b = {"values": [1, -0.0], "mean": 0.5}
        self.assertEqual(ties.signature(a), ties.signature(b))
        b["values"][1] = 0.0
        self.assertNotEqual(ties.signature(a), ties.signature(b))


if __name__ == "__main__":
    unittest.main()
