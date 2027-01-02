"""Check skill eligibility and spending rules on mixed source histories."""

import unittest

from review import records


class RefitTests(unittest.TestCase):
    def test_gate_uses_the_observed_count(self):
        for prefix in [
            "refit,pilot,200,0,0,1",
            "refit,pilot,200,0,1,0",
            "refit,pilot,200,0,0,0\nrefit,same,0,0",
        ]:
            raw = "refit,source,200,8,8,0,512,4096,0,0\n" + prefix
            rows = iter(line.split(",") for line in raw.splitlines())
            with self.assertRaisesRegex(ValueError, "gate|disagreement|alias"):
                next(records(rows, 200))

    def test_reject_a_skill_after_one_win(self):
        rows = iter(
            [["refit", "source", "200", "8", "8", "1", "460", "3680", "1", "0"]]
        )
        with self.assertRaisesRegex(ValueError, "insufficient successes"):
            next(records(rows, 200))


if __name__ == "__main__":
    unittest.main()
