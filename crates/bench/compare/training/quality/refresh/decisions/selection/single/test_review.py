"""The omitted rows are specified in live order, including singleton menus."""

import unittest

from gather import STEPS, UNION, verify
from review import deviation, policy


class Readouts(unittest.TestCase):
    def test_schedule_phase(self):
        self.assertEqual(len(UNION), 17)
        self.assertEqual({s % 28 for s in STEPS[140]}, {24})
        self.assertEqual(set(STEPS[128]).intersection(STEPS[140]), {1536})
        self.assertEqual(STEPS[128][0], 512)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            verify({"spec": {}}, "lake", 1, 2)

    def test_physical_action_ties_and_missing_labels(self):
        menus = [[2, 0, 1], [0], [1, 0], [0, 1]]
        observed = [[1, 1, 0], [0], [-1, 2], [3, 1]]
        teacher = [[0, 1, 0], [2], [-1, 2], [1, 3]]
        a, b = policy(menus, observed), policy(menus, teacher)
        self.assertEqual(a, (2, 0, 0, 0))
        diff = deviation(observed, teacher, a, b, 0)
        self.assertEqual(diff["withheld_changes"], 2)
        self.assertEqual(diff["withheld_rate"], 1.0)
        self.assertEqual(diff["changes"], 2)
        self.assertFalse(diff["identical"])
        self.assertEqual(diff["maximum"], 2)
        self.assertEqual(deviation(observed, teacher, a, b, 1)["withheld_changes"], 0)
        with self.assertRaises(ValueError):
            policy(menus[:-1], observed)


if __name__ == "__main__":
    unittest.main()
