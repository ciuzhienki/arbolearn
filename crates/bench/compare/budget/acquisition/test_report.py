"""Audit cost, pairing and return checks with one fitted problem."""

import unittest

import report


class TestAcquisition(unittest.TestCase):
    def setUp(self):
        self.key = ("confirmation", "Contracts")
        self.rows = [
            f"packet,Contracts,31842000,{arm},384,{cost},1,8,1,128,3,4,000000000,100000000"
            for arm, cost in [
                ("pilot", "0,0,0,0,0,0"),
                ("equal", "128,8,16,0,0,0"),
                ("exposure", "128,2,64,0,2,136"),
                ("error", "128,8,16,1,2,136"),
            ]
        ]

    def test_fallback_must_replay_equal(self):
        group = report.audit({self.key: self.rows})[self.key]
        self.assertEqual(group["error"][0].change, 1)
        for original, invalid in (
            ("128,8,16", "128,8,15"),
            ("128,8,16", "128,9,16"),
            ("2,136", "2,135"),
            ("3,4,", "3,5,"),
            ("3,4,", "3,nan,"),
            ("100000000", "200000000"),
            ("100000000", "000010000"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                last = self.rows[-1].replace(original, invalid)
                report.audit({self.key: [*self.rows[:-1], last]})

    def test_pairing_and_shared_values(self):
        for change in ("31842001", "31843000"):
            with self.assertRaises(ValueError):
                first = self.rows[0].replace("31842000", change)
                report.audit({self.key: [first, *self.rows[1:]]})
        with self.assertRaises(ValueError):
            first = self.rows[0].replace("3,4,", "3,5,")
            report.audit({self.key: [first, *self.rows[1:]]})

    def test_change_decomposes_including_zero(self):
        stats = report.signed([0, 3, -6, -1], "confirmation")
        self.assertEqual(stats["gain"] - stats["loss"], stats["mean"])
        self.assertEqual(
            (stats["wins"], stats["fails"], stats["seed"]), (1, 2, 31842002)
        )


if __name__ == "__main__":
    unittest.main()
