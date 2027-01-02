"""Test paid observations, missing evidence, conservative votes, and error limits."""

import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import front
import policy
import review
from frames import Sample
from policy import Block, decide


class Veto(unittest.TestCase):
    def test_empty(self):
        pool = front.Pool((1, 2, 3), [], None)
        self.assertEqual(list(front.requests([pool])), [])
        self.assertEqual(decide("tight", None, False, None), policy.Decision(False))
        self.assertEqual(decide("base", None, False, None), policy.Decision(True))

    def test_first_check(self):
        strong = Sample(16, 864, 1, (0, 0, 16, 0, 0, 0, 0, 0, 0), 0)
        self.assertTrue(front.tight(strong))
        self.assertFalse(
            front.tight(strong._replace(counts=(0, 0, 0, 0, 16, 0, 0, 0, 0)))
        )

    def test_rechecks(self):
        blocks = {(1, i): Block(20, -2, 17, 2) for i in range(4)}
        d = decide("cue", 1, None, blocks)
        self.assertEqual(d, policy.Decision(False, 80, 68, 4, 8))
        blocks[1, 3] = Block(20, -1, 17, 2)
        self.assertTrue(decide("edge", None, None, blocks).keep)
        self.assertTrue(decide("swap", 1, None, blocks).keep)

    def test_adaptive_pays_only_requested_blocks(self):
        one = Block(16, 1, 8, 20)
        choices = {(0, 0): one, (1, 1): one, (0, 2): one, (0, 3): one}
        self.assertEqual(decide("adaptive", None, None, choices).edge, 1)
        choices = {(0, 0): one, (1, 1): Block(20, 1, 4, 50), (1, 2): one, (1, 3): one}
        self.assertEqual(decide("adaptive", None, None, choices).edge, 3)

    def test_shuffled_cue(self):
        self.assertEqual(
            policy.assign((0, 1), 1)[1], {"cue": 1, "shuffle": 0, "swap": 0}
        )
        short = policy.history(iter(["H 0 93 1 1 80 20"]), 0, 93, Counter())
        self.assertEqual(short.cue, 0)
        self.assertEqual(policy.assign((short.cue, 1), 0)[1]["shuffle"], 1)

    def test_vote_uses_shared_unknowns(self):
        def possible_set(x):
            return {j for j in range(3) if x >> j & 1}

        sets = list(map(possible_set, range(8)))
        for c, t, a, b in product(sets, repeat=4):
            if a <= b:
                minimum = min(
                    int(bool(c & s)) - int(bool(t & s)) for s in sets if a <= s <= b
                )
                self.assertEqual(policy.vote(c, t, a, b), minimum)

    def test_threshold(self):
        self.assertEqual(policy.assess(-256, 1024), 0)
        self.assertEqual(policy.assess(-1024, 1024), 1)
        self.assertEqual(policy.assess(1024, 1024), -1)
        self.assertEqual(review.binomial(0, 0), 1)
        self.assertEqual(review.binomial(5, 1), 7 / 64)
        r = Counter(pools=1000)
        self.assertEqual(review.limits(r)[1:], ("-", 0))

    def test_both_panels(self):
        data = {
            (p, k): [1, 0] * 25
            for p in front.BLIND
            for k in (*review.MARGINS, *review.VOTES)
        }
        data["b", "split"] = [0] * 50
        with patch.object(review, "SIZE", 50):
            tables = review.compare(data)
        self.assertEqual(
            [row[-1] for row in tables["votes.tsv"].splitlines()[1:]], ["1", "0", "1"]
        )
        self.assertEqual(
            [row[-1] for row in tables["means.tsv"].splitlines()[1:]], ["1", "1"]
        )


if __name__ == "__main__":
    unittest.main()
