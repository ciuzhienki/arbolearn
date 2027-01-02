"""Stress the two gates using artificial counters and timings."""

import unittest

from audit import AXIS, DENSITY, DIRECT, EXACT, JOINT, PASS, WARM
from screen import assess
from start import UNIT


def sample():
    rows = {
        DIRECT: [0, 0, 0, 100 * UNIT, 69],
        EXACT: [0, 0, 0, None, 99],
        3: [0, 0, 0, None, 68],
    }
    times = {3: 100}
    for m in (AXIS, WARM, PASS, DENSITY, JOINT):
        rows[m + 1] = [0, 0, 0, None, 70 if m == WARM else 60 if m == AXIS else 69]
        rows[m + 11] = [0] * 7 + [90 if m == WARM else 100]
        times[m + 1] = 98
        times[m + 11] = 95 if m == WARM else 100
    return rows, {}, times, 3, None


class Gates(unittest.TestCase):
    def test_boundaries(self):
        jobs = [sample() for _ in range(48)]
        self.assertTrue(assess(jobs)["early"] and assess(jobs)["complete"])
        jobs[0][0][WARM + 11][7] += 1
        self.assertFalse(assess(jobs)["complete"])
        jobs[0][0][DIRECT][4] += 1
        self.assertFalse(assess(jobs)["pass"])

    def test_unspent_budget_and_completed_search_cost(self):
        jobs = [sample() for _ in range(48)]
        jobs[2][2][3] = 97
        jobs[2][2][WARM + 11] = 96
        outcome = assess(jobs)
        self.assertEqual(outcome["substitutions"], 1)
        self.assertFalse(outcome["pass"])
        self.assertTrue(outcome["unadjusted"])
        jobs[2][2][3] = 98
        self.assertTrue(assess(jobs)["early"])

    def test_one_exception_cannot_pay_for_everything(self):
        jobs = [sample() for _ in range(48)]
        for i, (r, _, _, _, _) in enumerate(jobs):
            r[AXIS + 11][7] = 1000 if i == 0 else 10
            r[WARM + 11][7] = 850 if i == 0 else 10
            for m in (PASS, DENSITY, JOINT):
                r[m + 11][7] = r[AXIS + 11][7]
        result = assess(jobs)
        self.assertTrue(result["original"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["leave_out_successes"], 0)

    def test_removing_seeds_preserves_original_halves(self):
        jobs = [sample() for _ in range(48)]
        self.assertEqual(assess(jobs)["leave_out_successes"], 24)
        for i, (r, _, _, _, _) in enumerate(jobs):
            if 2 <= i < 24:
                r[AXIS + 11][7] = 90
            elif i >= 24:
                r[AXIS + 11][7] = 135
        self.assertEqual(assess(jobs)["leave_out_successes"], 23)

    def test_unbalanced_lengths(self):
        jobs = [sample() for _ in range(48)]
        for i, job in enumerate(jobs):
            job[0][3][4] = 70 if i % 2 else 61
        self.assertFalse(assess(jobs)["early"])
        with self.assertRaises(ValueError):
            assess(jobs[2:])


if __name__ == "__main__":
    unittest.main()
