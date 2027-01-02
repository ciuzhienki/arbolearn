"""Post hoc checks on finite batches, independent of the long-horizon recursion."""

import unittest
from fractions import Fraction as Q
from itertools import product

from origin import sign, vote
from relink import Path, Record, backward, depth, forward, groups

HALF = Q(1, 2)


def batch(meet, actions, rewards, center=0):
    # Both cues are zero. The action pair at each time lists left, then right.
    paths = []
    for root in (0, 1):
        rows = []
        for t, pair in enumerate(actions):
            mode = 1 if meet[t] else root
            target = Q(1 if pair[root] else 3, 4)
            reward = rewards[root] - center if t + 1 == len(actions) else 0
            rows.append(Record((0, mode), pair[root], target, HALF, reward))
        paths.append(Path(root, tuple(rows)))
    return paths


def difference(paths, rule):
    values = backward(paths, rule)
    return values[1] - values[0]


def check_observed(paths):
    """Necessary consistency checks on observed actions alone."""
    for t in range(depth(paths)):
        for indices in groups(paths, t).values():
            unique = {paths[i].rows[t].action: paths[i].rows[t] for i in indices}
            p = sum(r.target for r in unique.values())
            q = sum(r.proposal for r in unique.values())
            if q > 1 or p > 1 or (q == 1 and p < 1):
                raise ValueError("inconsistent observed action mass")


class Origin(unittest.TestCase):
    def test_strict_reversal(self):
        args = (False, True), ((1, 0), (1, 0)), (1, 0)
        for rule, gap in (("Pool", Q(1, 4)), ("Table", Q(1, 8))):
            self.assertEqual(difference(batch(*args), rule), gap)
            self.assertEqual(difference(batch(*args, HALF), rule), -gap)

    def test_last_meeting(self):
        # Exhaust synthetic action/outcome tables including repeated meetings.
        pairs = tuple(product((0, 1), repeat=2))
        for actions in product(pairs, repeat=3):
            delta = tuple(left - right for left, right in actions)
            for end, rewards, center in product((False, True), pairs, (0, HALF)):
                paths = batch((False, True, end), actions, rewards, center)
                tail = delta[-1] if end else sum(delta[1:])
                expected = vote(*rewards, delta[0], tail, True, bool(center))
                for rule in ("Pool", "Table"):
                    self.assertEqual(sign(difference(paths, rule)), expected)

    def test_missing_actions(self):
        args = (False,), ((1, 0),), (1, 1)
        self.assertEqual(difference(batch(*args), "Table"), HALF)
        self.assertEqual(difference(batch(*args, 1), "Table"), 0)
        self.assertEqual(vote(0, 0, None, 1, True, True), -1)

    def test_observed_mass(self):
        paths = batch((True,), ((1, 0),), (1, 1))
        check_observed(paths)
        check_observed([*paths, paths[0]])
        for change in ({"proposal": 1}, {"target": 1}, {"target": HALF}):
            row = paths[1].rows[0]._replace(**change)
            bad = [paths[0], Path(1, (row,))]
            self.assertEqual(len(groups(bad, 0)), 1)
            with self.assertRaisesRegex(ValueError, "action mass"):
                check_observed(bad)

    def test_discount_is_not_a_likelihood(self):
        paths = batch((True,), ((1, 0),), (1, 1))
        paths[0] = paths[0]._replace(discount=HALF)
        self.assertEqual(difference(paths, "Pool"), HALF)
        with self.assertRaisesRegex(ValueError, "unit discounts"):
            forward(paths, True, normalize=True)


if __name__ == "__main__":
    unittest.main()
