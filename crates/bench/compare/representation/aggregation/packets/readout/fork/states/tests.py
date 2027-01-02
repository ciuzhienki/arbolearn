"""Small, synthetic checks for the state comparison rules."""

import unittest
from types import SimpleNamespace

import review


def sample(position=0, speed=0, effect=(1, 1), actions=(0, 2), **fields):
    trial = SimpleNamespace(
        panel="confirmation",
        task="pendulum",
        view="History",
        width=2,
        block=0,
        root=3,
        step=1,
        old_gap=1.0,
        new_gap=0.0,
        cross=SimpleNamespace(
            old=SimpleNamespace(play=actions[0]), new=SimpleNamespace(play=actions[1])
        ),
    )
    vars(trial).update(fields)
    row = [""] * 10 + [f"{position} 0", "0 0", f"{speed} 0"]
    return review.point(SimpleNamespace(trial=trial, row=row, first=effect))


class StateChecks(unittest.TestCase):
    def test_ties_and_reversals_are_undecided(self):
        for effects in ((0, 1), (-1, 0), (-1, 1), (1, -1)):
            self.assertIsNone(sample(effect=effects).choice)
        self.assertIsNone(sample(new_gap=1.0).model)
        self.assertEqual(sample(effect=(-2, -1)).choice, 0)

    def test_only_matching_horizons_and_policies_share_votes(self):
        a = sample()
        b = sample(speed=1, effect=(-2, -1))
        other = [
            sample(step=2),
            sample(block=1),
            sample(width=4),
            sample(root=4),
            sample(panel="holdout"),
            sample(actions=(2, 0)),
        ]
        review.compare([a, b, *other])
        self.assertEqual(a.votes, (1, 1))
        self.assertTrue(all(p.votes == (0, 1) for p in other))
        with self.assertRaisesRegex(ValueError, "identical recorded states"):
            review.compare([sample(), sample(effect=(-1, -1))])

    def test_predict_physical_actions_without_holdout_leakage(self):
        a = sample(effect=(-1, -1))
        b = sample(1, 1)
        q = sample(0.4, 1, panel="holdout", root=9, actions=(2, 0))
        missing = sample(panel="holdout", width=4)
        review.transfer([q, missing, a, b, sample(0.4, 1, step=2)])
        self.assertEqual(q.donors, 2)
        self.assertEqual([p.choice for p in q.predictions], [0, 2])
        self.assertEqual(missing.donors, 0)

    def test_the_first_donor_wins_distance_ties(self):
        a, b = sample(), sample(1, 1)
        q = sample(0.5, 0.5, panel="holdout")
        review.transfer([a, b, q])
        self.assertTrue(all(p is a for p in q.predictions))


if __name__ == "__main__":
    unittest.main()
