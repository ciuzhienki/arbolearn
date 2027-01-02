"""Exercise pairing, changed replays and missing observations without a worker."""

import unittest

from check import paired, read, verify


class Conditions(unittest.TestCase):
    def test_ratio_before_median(self):
        template = read("probe.csv")[0]
        rows = []
        for rep, (idle, sibling) in enumerate([(1, 2), (10, 40), (100, 300)]):
            for tag, x in [("idle", idle), ("sibling", sibling), ("other", idle)]:
                rows.append(
                    dict(
                        template,
                        rep=rep,
                        condition=tag,
                        median_ns=x,
                        p95_ns=x,
                    )
                )
        self.assertIn(("median_ns", "sibling", "idle", 3.0, 3), paired(rows))

    def test_all_three_conditions_must_share_a_worker(self):
        rows = read("probe.csv")[:3]
        changed = [dict(row, rep=1, cpu="99") for row in rows]
        for bad in (
            [],
            rows[:2],
            rows * 2,
            rows + changed,
            [*rows[:2], dict(rows[2], replay="other")],
            [*rows[:2], dict(rows[2], first_ns="-1")],
        ):
            with self.assertRaises(ValueError):
                list(paired(bad))

    def test_process_pairs(self):
        cores, metrics = read("cores.csv"), read("evidence.csv")
        verify(cores[::-1], metrics)
        with self.assertRaises(ValueError):
            verify(cores[1:], metrics)
        with self.assertRaises(ValueError):
            verify(cores, metrics[1:])
        with self.assertRaises(ValueError):
            verify(cores, [dict(metrics[0], paired_ratio="0"), *metrics[1:]])


if __name__ == "__main__":
    unittest.main()
