"""Check the guard's payoff implications and count Hex transitions offline."""

import unittest
from itertools import product
from math import comb


def ceiling(n):
    return sum(comb(n, k) * comb(k, k // 2) * (n - k) for k in range(n))


def enumerate_edges(n):
    # Alternate owners and fill one square. Count even the transitions to known states.
    layer = {(0, 0)}
    count = 0
    while layer:
        following = set()
        for own, other in layer:
            empty = (1 << n) - 1 - (own | other)
            while empty:
                bit = empty & -empty
                empty ^= bit
                following.add((other, own | bit))
                count += 1
        layer = following
    return count


class TestAfford(unittest.TestCase):
    def test_accepted_declines(self):
        # Each check either returns the true threshold result or runs out of steps.
        declines = set()
        for old, new in product((-1, 0, 1), repeat=2):
            for first, second in product((new >= 0, None), (old >= 1, None)):
                accept = first is True or second is False
                if accept and new < old:
                    declines.add((old, new))
        self.assertEqual(declines, {(1, 0), (0, -1)})

    def test_monotone_game(self):
        for n in range(10):
            self.assertEqual(enumerate_edges(n), ceiling(n))
        self.assertEqual(ceiling(9), 19_107)
        self.assertEqual(3**9, 19_683)


if __name__ == "__main__":
    unittest.main()
