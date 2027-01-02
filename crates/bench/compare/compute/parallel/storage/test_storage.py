"""Test exact labels, ticket addresses, and the paired screens without archives."""

import unittest
from collections import Counter
from types import SimpleNamespace

from evidence import WEIGHT, Trial, interval, measures
from oracle import DEN, Score, solve
from panel import CELLS, DEVELOP, blocks, direct, parse


def branches(state, action, q):
    t, b, g, w = state
    p = (2,) * 6 + (6,) * 3 + (4,) * 8 + (6,) * 5 + (4,) * 2
    demand = p[t] // 2 + 2 + w
    for offset, count in ((16, q), (1, 128 - q), (0, 256), (-1, 128)):
        diff = demand + offset - b - action
        fee = p[t] * action + (action - g) ** 2
        if diff > 0:
            fee += 256 + 32 * diff
        elif diff < -31:
            fee += 2 * (-31 - diff)
        for outcome, weather in enumerate(((7, 1), (2, 6))[w]):
            new = ((t + 1) % 24, min(31, max(0, -diff)), action, outcome)
            yield count * weather, new, fee, max(diff, 0), diff > 0 and offset == 16


def brute(start, u, q):
    cost = recourse = shortfall = repeat = spike = 0
    maxima = Counter()
    for weight, state, fee, x, s in branches(start, u, q):
        outcomes = [
            sum(p * (v - 3 * z[1]) for p, z, v, _, _ in branches(state, a, q))
            for a in range(8)
        ]
        recourse += weight * (4096 * fee + min(outcomes))
        for prob, last, paid, y, t in branches(state, direct(state), q):
            n = weight * prob
            cost += n * (fee + paid - 3 * last[1])
            shortfall += n * int(x + y > 0)
            repeat += n * int(min(x, y) > 0)
            spike += n * int(s or t)
            maxima[max(x, y)] += n
    remaining = 4096**2
    tail = 0
    for k in sorted(maxima, reverse=True):
        take = min(remaining, 20 * maxima[k])
        tail += k * take
        remaining -= take
    return Score(cost, recourse, shortfall, repeat, spike, tail)


class Storage(unittest.TestCase):
    def test_forward_law_and_free_second_move(self):
        for t, q in ((5, 1), (23, 4), (18, 4)):
            rows = solve(t, q, 2)
            for b, g, w in ((0, 7, 1), (31, 0, 0), (13, 3, 1), (7, 2, 0)):
                start = (t, b, g, w)
                for i, answer in enumerate(rows[start]):
                    self.assertEqual(answer, brute(start, i, q))

    def test_bound_handles_hidden_tail(self):
        lo, hi, ok = interval([2 * DEN] * 128, 200)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 1)
        self.assertFalse(ok)
        low, high, passed = interval([2 * DEN] * 2048, 200)
        self.assertTrue(0 < low < 1 < high and passed)
        with self.assertRaises(ValueError):
            interval([3 * DEN], 1)

    def test_severe_count_uses_blocks(self):
        def trial(gain):
            estimates = [
                Score(k * DEN, 0, 0, 0, 0, 0) for k in (max(-gain, 0), max(gain, 0))
            ]
            names = {"a": SimpleNamespace(action=0), "b": SimpleNamespace(action=1)}
            return Trial(None, names, estimates, 0, 0)

        gains = [-32, -32, 32, 32] + [1] * 60
        fields, failures, _, _ = measures([trial(g) for g in gains], "a", "b")
        self.assertEqual(fields["loss_blocks"], 1)
        self.assertEqual(fields["severe_losses"], 2)
        self.assertNotIn("gross", failures)
        gains[:4] = [-32, 32, -32, 32]
        _, failures, _, _ = measures([trial(g) for g in gains], "a", "b")
        self.assertIn("gross", failures)

    def test_unequal_repetition_weights(self):
        slots = {"a": SimpleNamespace(action=0), "b": SimpleNamespace(action=1)}
        rows = []
        for gain, r in ((0, 1), (-32, 2), (40, 2)):
            costs = [
                Score(k * DEN, 0, 0, 0, 0, 0) for k in (max(-gain, 0), max(gain, 0))
            ]
            rows.extend([Trial(None, slots, costs, 0, 0, WEIGHT // r)] * 2)
        info, _, _, sums = measures(rows, "a", "b")
        self.assertEqual(
            (info["gain"], info["loss_blocks"], info["severe_wins"]), (2, 0.5, 2)
        )
        self.assertEqual(sums, [0, -32 * DEN * WEIGHT, 40 * DEN * WEIGHT])
        lo, hi, clear = interval(sums, 127, scale=2 * DEN * WEIGHT, roots=2)
        self.assertTrue(lo < 2 < hi and not clear)

    def test_shared_keys_and_distinct_validation_states(self):
        key = bytes(16)
        rows = list(blocks("development", key, DEVELOP))
        self.assertEqual(len(rows), 32 * len(CELLS) * 2)
        self.assertEqual(len({x.planner for x in rows}), 32)
        self.assertEqual(len({x.order for x in rows[:8]}), 1)
        cases = blocks(
            "validation", key, {"8-ordered": ["Independent"]}, [5] * 281 + [4] * 1767
        )
        self.assertEqual(len({x.state for x in cases}), 2048)

    def test_ledger_rejects_unpaid_step(self):
        case = next(blocks("development", bytes(16), DEVELOP))
        raw = (
            [case.order[0], 10, 1536, 1472, 3072, 0, 0, 0, 0, 0, 0] + [8] * 8 + [0] * 8
        )
        self.assertEqual(parse(case, "Independent", raw).calls, 1536)
        raw[2] -= 1
        with self.assertRaises(ValueError):
            parse(case, "Independent", raw)


if __name__ == "__main__":
    unittest.main()
