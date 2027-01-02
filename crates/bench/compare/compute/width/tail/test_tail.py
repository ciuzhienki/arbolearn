"""Check the transition cap and the limits of lifting one solved continuation."""

import itertools
import unittest
from functools import cache


@cache
def paths(empty, passed):
    # Allow all legal placement counts, as well as a forced pass.
    options = [(1, 1)] if passed else [tuple(1 + x for x in paths(empty, True))]
    if empty:
        edges, length = paths(empty - 1, False)
        options.extend((k * (1 + edges), 1 + length) for k in range(1, empty + 1))
    return tuple(map(max, zip(*options, strict=True)))


class TestTail(unittest.TestCase):
    def test_forced_pass_and_branching(self):
        limit = 2
        for n in range(10):
            if n:
                limit = 1 + n * (1 + limit)
            self.assertEqual(paths(n, False), (limit, 2 * n + 2))
            self.assertEqual(paths(n, True), (limit - 1, 2 * n + 1))
        self.assertEqual(65 * paths(9, False)[1] + 27, 1_327)

    def test_one_solved_child(self):
        # Unknown siblings can take any value. Unforced decisions for both sides cannot both be certified by this one line.
        values = (-1, 0, 1)
        for result in values:
            self.assertEqual(len({max(result, s) for s in values}) == 1, result == 1)
            self.assertEqual(len({min(result, s) for s in values}) == 1, result == -1)
            payoffs = {
                max(a, min(b, result)) for a, b in itertools.product(values, repeat=2)
            }
            self.assertGreater(len(payoffs), 1)


if __name__ == "__main__":
    unittest.main()
