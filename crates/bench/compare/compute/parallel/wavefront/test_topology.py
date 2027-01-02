"""Small increasing trees. These tests need neither the model nor CUDA."""

import unittest
from itertools import product


def optimum(parent, width, single=False):
    """Minimum waves over all legal contiguous partitions, starting at the end."""
    n = len(parent) - 1
    lengths = [0]
    for end in range(1, n + 1):
        ways = []
        for left in range(max(1, end - width + 1), end + 1):
            group = range(left, end + 1)
            if any(parent[j] in group for j in group):
                continue
            if single and sum(j in parent for j in group) > 1:
                continue
            ways.append(1 + lengths[left - 1])
        lengths.append(min(ways))
    return lengths[n]


def waves(parent, width, single=False):
    """Use sparse identifiers in increasing order. Start at a nonzero root."""
    ids = [5 + i * (i + 2) for i in range(len(parent))]
    remaining = len(parent) - 1
    count = 0
    while remaining:
        candidates = range(remaining, max(0, remaining - width), -1)
        limit = max(ids[parent[i]] for i in candidates)
        writers = 0
        for j in candidates:
            writers += int(j in parent)
            if ids[j] <= limit or (single and writers > 1):
                break
            remaining -= 1
        count += 1
        if count >= len(parent):
            raise ValueError("empty wave")
    return count


class Waves(unittest.TestCase):
    def test_every_contiguous_partition(self):
        for n in range(8):
            for parents in product(*(range(j) for j in range(1, n + 1))):
                tree = (-1, *parents)
                for single in (False, True):
                    for w in (2, 4, 32):
                        result = waves(tree, w, single)
                        self.assertEqual(result, optimum(tree, w, single), (tree, w))

    def test_last_parent_does_not_bound_a_window(self):
        tree = (-1, 0, 0, 2, 1)
        self.assertEqual(waves(tree, 32), 2)
        self.assertEqual(waves(tree, 32, True), 3)
        self.assertEqual(waves((-1, *range(64)), 32), 64)
        self.assertEqual(waves((-1, *([0] * 33)), 32), 2)


if __name__ == "__main__":
    unittest.main()
