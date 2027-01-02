"""Exercise consistency checks on synthetic summaries without running a panel."""

import unittest

from verify import check_group


class Verification(unittest.TestCase):
    def test_reject_changed_results(self):
        first = {
            "n": 384,
            "flat": 2224,
            "original_low": 4032,
            "original_high": 4032,
            "ambiguous": 0,
            "floor": 2957,
        }
        joint = {"n": 384, "flat": 2224, "floor": 118}
        check_group("prior0", first, joint)
        for changed in (
            {"ambiguous": 1},
            {"original_high": 4033},
            {"original_low": 4031},
            {"n": 383},
        ):
            with self.assertRaises(ValueError):
                check_group("prior0", first | changed, joint)
        with self.assertRaises(ValueError):
            check_group("prior0", first, joint | {"floor": 119})


if __name__ == "__main__":
    unittest.main()
