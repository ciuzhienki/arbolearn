"""Check the joint penalty and vote bounds on small synthetic trees."""

import unittest
from fractions import Fraction as F

from envelope import Edge, Node
from relax import retained, score, values


class Relax(unittest.TestCase):
    def test_unequal_prior_and_vote(self):
        edges = (Edge(1, Node(1, 0)), Edge(3, Node(1, 1)))
        self.assertEqual(values(Node(3, -1, edges)), (F(1, 6), 1))
        self.assertEqual(values(Node(3, 2, edges)), (F(3, 4), F(4, 3)))
        self.assertEqual(values(Node(3, F(7, 8), edges)), (F(3, 4), 1))

    def test_fixed_leaves_and_signed_rewards(self):
        child = Node(4, 0, (Edge(1, Node(3, 1)),))
        self.assertEqual(values(child), (F(3, 4), 1))
        parent = Node(5, 0, (Edge(2, child, reward=F(2, 5), scale=F(-1, 2)),))
        self.assertEqual(values(parent), (F(-1, 10), F(1, 40)))

    def test_moving_vote_changes_decision(self):
        child = Node(3, 0, (Edge(1, Node(2, 1)),))
        root = Node(5, 0, (Edge(1, child), Edge(1, Node(1, F(3, 4)))))
        self.assertEqual(retained(root), (0, 1))
        original = Node(5, 0, (Edge(1, Node(3, F(2, 3))), root.edges[1]))
        self.assertEqual(retained(original), (1,))

    def test_root_prior_and_bound_direction(self):
        # With D = 4 and c = 1/4, a prior of (2, 1) requires a gap of 1/12 for a tie.
        for gap, expected in [(F(1, 12), (0, 1)), (F(1, 13), (0,))]:
            root = Node(5, 0, (Edge(2, Node(2, 0)), Edge(1, Node(2, gap))))
            self.assertEqual(retained(root), expected)
        row = score((0, 26, 52), 2, (0, 1))
        self.assertEqual((row["floor"], row["severe"], row["wins"]), (26, 1, 0))


if __name__ == "__main__":
    unittest.main()
