"""Small counterexamples for the retrospective decomposition."""

import unittest

from attribution import Play, audit, parse


class AttributionTests(unittest.TestCase):
    def test_a_mask_can_lose_value_and_still_leave_room_for_search(self):
        menu = {0, 1}
        original = Play(1, 1, 3, 8, 120)
        corrected = Play(1, 0, 3, 8, 120)
        cover, align, delta, _ = audit(
            menu, [6, 4, 9], [0, 1, 4], [1, 2, 0], original, corrected
        )
        self.assertEqual(cover["excluded"], 1)
        self.assertEqual(cover["retained_missed"], 0)
        self.assertEqual(cover["excluded_loss"], 3)
        self.assertEqual(cover["inside_loss"], 2)
        self.assertEqual(align["conflict_hit_loss"], 2)
        self.assertEqual(align["search_residual"], 0)
        self.assertEqual(delta, {"prefix": 0, "full": -2, "pair": -2})

    def test_ties_are_sets(self):
        # The exact fitted solution permits both a right and a wrong action.
        old = Play(0, 0, 7, 6, 90)
        cover, align, _, case = audit(
            {0, 1, 2}, [0, 1, 1], [2, 2, 1], [0, 0, 0], old, old
        )
        self.assertEqual(cover["retained_missed"], 1)
        self.assertEqual(align["model_conflict"], 0)
        self.assertEqual(align["compatible_hit"], 1)
        self.assertEqual(case[:4], [6, 7, 6, 3])

    def test_finite_search_can_beat_the_fitted_optimum(self):
        old = Play(1, 0, 3, 6, 90)
        corrected = Play(1, 1, 3, 6, 90)
        cover, align, delta, _ = audit({0, 1}, [5, 1], [1, 2], [1, 1], old, corrected)
        self.assertEqual(cover["full_only"], 1)
        self.assertEqual(align["fitted_floor"], 4)
        self.assertEqual(align["search_residual"], -4)
        self.assertEqual(delta["pair"], 4)

    def test_match_the_archived_root_before_attribution(self):
        seed = 0x6472_6177_0000_0000 + 1024
        key = (0, "Lake", 0, 0)
        row = [
            "draw_attr",
            *key,
            seed,
            0,
            1,
            *([0] * 10),
            1,
            1,
            2,
            *([0, 0, 1] * 3),
        ]
        old = [
            "draw_root",
            *key,
            seed - 1024,
            seed,
            seed | (1 << 63),
            1,
            *([0] * 9),
        ]

        def read():
            return parse(key, list(map(str, row)), iter([list(map(str, old))]))

        self.assertEqual(read()[1:3], ("singleton", {0}))
        for fields, i, invalid in (
            (old, 13, 2),
            (row, 7, 2),
            (row, 15, 1),
            (row, 21, 2),
        ):
            previous, fields[i] = fields[i], invalid
            with self.assertRaises(AssertionError):
                read()
            fields[i] = previous


if __name__ == "__main__":
    unittest.main()
