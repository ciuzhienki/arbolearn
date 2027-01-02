"""Synthetic Othello traces. No saved positions, model or device are needed."""

import unittest

import transition as t

# Fourteen holes. Move 0 eliminates White. Move 8 leaves White a forced pass.
ROOT = (0xFFFF4222FFFFFCFC, 0x202, 0, 0)
WHITE = (2, 0xFFFF4222FFFFFFFC, 1, 0)
BLACK = (0xFFFF4222FFFFFFFC, 2, 0, 1)
START = ((1 << 28) | (1 << 35), (1 << 27) | (1 << 36), 0, 0)


def event(i, move, board, done=False):
    own, opp, player, passes = board
    return [i, move, own, opp, player + 2 * passes, done]


def counts(**pairs):
    result = [0] * 65
    for key, value in pairs.items():
        result[int(key[1:])] = value
    return result


def ending(budget=32):
    trace = [
        event(0, 0, ROOT, True),
        event(1, 8, ROOT),
        event(3, 64, WHITE),
        event(4, 0, BLACK, True),
    ]
    trace.extend([None] * (budget - len(trace)))
    return trace, counts(a0=budget // 2, a8=budget // 2)


def transpose():
    # Two pairs of move orders each converge on one board after three moves.
    tail = [20, 9, 0, 10, 1, 2, 3, 8, 16]
    paths = [
        [19, 18, 26, *tail],
        [26, 18, 19, *tail],
        [37, 45, 44, 29],
        [44, 45, 37, 29],
    ]
    states = [START] * len(paths)
    trace = []
    for level in range(12):
        for i, path in enumerate(paths):
            if level < len(path):
                move = path[level]
                trace.append(event(len(trace), move, states[i]))
                states[i] = t.successor(states[i], move)
    return trace, counts(a19=12, a26=12, a37=4, a44=4)


class Rules(unittest.TestCase):
    def test_edges_in_mover_coordinates(self):
        self.assertEqual(t.successor(ROOT, 8), WHITE)
        self.assertEqual(t.successor(WHITE, 64), BLACK)
        self.assertEqual(t.successor(BLACK, 0), (0, BLACK[0] | 3, 1, 0))
        self.assertEqual(t.successor(START, 19), (0x1000000000, 0x818080000, 1, 0))
        for move in (64, 0, 27):
            with self.assertRaises(ValueError):
                t.successor(START, move)

    def test_terminal_rules(self):
        corner = (1, 1 << 63, 0, 0)
        after = t.successor(corner, 64)
        self.assertFalse(t.terminal(after))
        stop = t.successor(after, 64)
        self.assertEqual(stop, (1, 1 << 63, 0, 2))
        self.assertTrue(t.terminal(stop))
        self.assertTrue(t.terminal((t.FULL ^ 1, 1, 0, 0)))
        self.assertTrue(t.terminal(t.successor(ROOT, 0)))
        with self.assertRaises(ValueError):
            t.successor(stop, 64)


class Traces(unittest.TestCase):
    def test_gaps_and_padding(self):
        for budget in (32, 128):
            self.assertEqual(t.check(ROOT, *ending(budget)), (4, 2))

    def test_wrong_next_board_or_player(self):
        for index, field, replacement in (
            (1, 2, ROOT[0] ^ (1 << 63)),
            (2, 2, WHITE[0] ^ 1),
            (2, 4, 0),
            (3, 4, 0),
            (3, 5, False),
            (2, 5, True),
            (0, 1, 64),
            (2, 1, 0),
        ):
            trace, visits = ending()
            trace[index][field] = replacement
            with self.assertRaises(ValueError):
                t.check(ROOT, trace, visits)

    def test_bad_record_types(self):
        for field, value in (
            (0, False),
            (1, True),
            (2, float(ROOT[0])),
            (3, -1),
            (4, 4),
            (5, 1),
            (2, 1 << 64),
        ):
            trace, visits = ending()
            trace[0][field] = value
            with self.assertRaises(ValueError):
                t.check(ROOT, trace, visits)
        trace, visits = ending()
        for board in (
            (True, 2, 0, 0),
            (1, 1, 0, 0),
            (0, 2, 1, 0),
            (2, 1, 0, 2),
            ROOT[:3],
        ):
            with self.assertRaises(ValueError):
                t.check(board, trace, visits)
        for first in ([], None, 0, trace[0][:-1]):
            with self.assertRaises(ValueError):
                t.check(ROOT, [first, *trace[1:]], visits)

    def test_visit_numbers_and_counts(self):
        trace, visits = ending()
        for invalid in (
            visits[:-1],
            counts(a0=15, a8=17),
            counts(a1=16, a8=16),
            counts(a0=16, a8=15),
            counts(a0=16, a8=16, a9=False),
        ):
            with self.assertRaises(ValueError):
                t.check(ROOT, trace, invalid)
        for i, v in ((0, -1), (2, 1), (2, 4), (3, 32), (1, 2)):
            trace, visits = ending()
            trace[i][0] = v
            with self.assertRaises(ValueError):
                t.check(ROOT, trace, visits)
        with self.assertRaises(ValueError):
            t.check(ROOT, [None] * 32, visits)

    def test_duplicate_and_unreachable_edge(self):
        trace, visits = ending()
        trace[1] = event(1, 0, ROOT, True)
        with self.assertRaises(ValueError):
            t.check(ROOT, trace, visits)
        trace, visits = ending()
        trace[3] = event(4, 64, WHITE)
        trace[4] = event(6, 0, BLACK, True)
        with self.assertRaisesRegex(ValueError, "repeated expansion"):
            t.check(ROOT, trace, visits)

    def test_distinct_nodes_at_the_same_position(self):
        trace, visits = transpose()
        for i in (12, 13):
            self.assertEqual(trace[i][1:5], [20, 0x1000040000, 0x81C080000, 1])
        self.assertEqual(t.check(START, trace, visits), (32, 0))
        # One root branch cannot receive two visits in the same round.
        trace[5] = [5, *trace[4][1:]]
        with self.assertRaisesRegex(ValueError, "root visits"):
            t.check(START, trace, visits)

    def test_halving_with_a_partial_last_round(self):
        valid = counts(a0=5, a1=13, a2=14)
        self.assertEqual(list(map(len, t.rounds(valid))), [3] * 5 + [2] * 8 + [1])
        with self.assertRaises(ValueError):
            list(t.rounds(counts(a0=6, a1=13, a2=13)))


if __name__ == "__main__":
    unittest.main()
