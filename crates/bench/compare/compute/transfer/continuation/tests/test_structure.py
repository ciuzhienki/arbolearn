# usage: python3 -BS tests/test_structure.py [--all]
"""Compare a post hoc closed form with dynamic programming, without using any records."""

import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "drift"))
from model import action


def solution(x, t, c, r, n, ones, correct):
    """Give Greedy and Plan using integer advantages of reporting one."""
    balance = 2 * c.bit_count() - t
    if balance:
        return (int(balance > 0),) * 2
    sign = 2 * x - 1
    change = 2 * (r & 1) - 1 if t else 0
    now = 6 * (2 * ones - n) + (2 * sign + change) * (n + 2)
    future = sign * (2 * correct - 3 * n) * (n + 2)
    return int(now > 0), int(now * (3 * n + 2) + future > 0)


HISTORIES = tuple(
    (x, t, c, r)
    for t in range(4)
    for x, c, r in product(range(2), range(1 << t), range(1 << t))
)


def verify(counts):
    for x, t, c, r in HISTORIES:
        greedy, plan = solution(x, t, c, r, *counts)
        args = x, t, c, r & 1, *counts
        if greedy != action(*args, False)[0] or plan != action(*args, True)[0]:
            raise ValueError(f"policy disagreement at {args}")
    return len(HISTORIES)


class StructureTests(unittest.TestCase):
    def test_representative_models(self):
        for counts in ((0, 0, 0), (8, 1, 4), (16, 16, 48), (56, 27, 86), (56, 0, 0)):
            self.assertEqual(verify(counts), 170)

    def test_previous_report_and_tie(self):
        # G is one with probability 1/4. The immediate advantage is exactly zero.
        self.assertEqual(solution(1, 2, 1, 1, 2, 0, 6), (0, 1))
        self.assertEqual(solution(1, 2, 2, 3, 2, 0, 6), (0, 1))
        self.assertEqual(solution(1, 2, 1, 0, 2, 0, 6), (0, 0))


if __name__ == "__main__":
    if sys.argv[1:] == ["--all"]:
        total = sum(
            verify((n, g, c))
            for n in range(0, 57, 8)
            for g in range(n + 1)
            for c in range(3 * n + 1)
        )
        if total != 4_723_280:
            raise ValueError("incomplete history grid")
        print(f"Both direct choices agreed on all {total:,} model and history pairs")
    else:
        unittest.main()
