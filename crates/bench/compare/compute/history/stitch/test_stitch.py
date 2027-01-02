# usage: python3 -BS test_stitch.py
"""Synthetic checks for independent joins, missing support, accounting, and gates."""

import math
import statistics as st
import unittest
from collections import Counter
from itertools import product

from analysis import gate, interval
from design import (
    DENSITY,
    STOPS,
    TASKS,
    draw,
    forward,
    greedy,
    grid,
    metrics,
    offers,
    positions,
    solve,
    table,
)
from verify import fallback, labels, replay, schedules


def observations(task, panel="screen"):
    args = ["9", "13", "14", "21", task, panel, "2"]
    laws = list(offers(task, positions(args)[:5]))
    n = len(laws) // 3
    phase = [int(3 * draw(21, i)) for i in range(n)]
    bits = []
    for b in range(32):
        for k, (p, _, _) in enumerate(laws):
            for j in range(3):
                bits.append("1" if draw(9, b * 9 * n + 3 * k + j) < p else "0")
    return {"args": args, "tape": ["".join(bits), phase]}


class Tests(unittest.TestCase):
    def test_targets_and_gaps(self):
        # Both roots share a continuation. The next action has three possible rows.
        data = [
            [(0, 0.0, 2)] * 3,
            [(0, 1.0, 2)] * 3,
            [(1, 1.0, 3)] * 3,
            [(2, r, None) for r in (2.0, 3.0, 4.0)],
        ]
        pi = [3, 3, 1, 2]
        f = {2: 6.0, 3: 8.0}
        for kind, y, states in (("D", 3.0, [2, 3]), ("T", 2.5, [3]), ("J", 1.25, [])):
            self.assertEqual(fallback(kind, data, [2, 3], pi), ([], states))
            ys = labels(kind, data, 0.5, pi, f)
            self.assertEqual(ys[0], y)
            self.assertEqual(ys[3], 1 + y)
        absent = [3, 3, 0, 1]
        self.assertEqual(
            labels("D", data, 0.5, pi, f), labels("J", data, 0.5, absent, f)
        )
        self.assertEqual(labels("J", data, 0.5, [3, 3, 1, 1], f)[0], 2.5)
        self.assertEqual(greedy((1.0, 1.0, 0.0)), (0,))
        mixed = [[(a, 0.0, None) for a in (0, 0, 1)]]
        self.assertEqual(fallback("J", mixed, [0], [2]), ([0], [0]))

    def test_independent_layers(self):
        def conditioned(y, z):
            rows = [
                [(0, 0.0, 1 + y)] * 3,
                [(0, float(1 - z), None)] * 3,
                [(0, float(z), None)] * 3,
            ]
            return labels("J", rows, 1.0, [3, 0, 0], {})[0]

        self.assertEqual(
            st.fmean(conditioned(*p) for p in product((0, 1), repeat=2)), 0.5
        )
        self.assertEqual(st.fmean(conditioned(y, y) for y in (0, 1)), 1)

    def test_matched_schedules(self):
        for task in TASKS:
            row = observations(task)
            law = replay(row)
            dense, sparse = (schedules(row, law, x) for x in (False, True))

            def pool(frames, t):
                return Counter(
                    (s, *e)
                    for group, _, _ in frames[:t]
                    for s, edges in enumerate(group)
                    for e in edges
                )

            for t in STOPS:
                self.assertEqual(pool(dense, t), pool(sparse, t))
            self.assertNotEqual(pool(dense, 1), pool(sparse, 1))
            tape = row["tape"]
            tape[0] = str(1 - int(tape[0][0])) + tape[0][1:]
            with self.assertRaises(ValueError):
                replay(row)

    def test_oracle(self):
        for task in TASKS:
            screen = positions(observations(task)["args"])[5:]
            hidden = positions(observations(task, "a")["args"])[5:]
            self.assertFalse(set(screen) & set(hidden))
            laws = table(task, screen)
            out = solve(task, laws)
            self.assertAlmostEqual(
                forward(task, laws, greedy(out[1])), st.fmean(out[0])
            )
            self.assertEqual(
                metrics(task, laws, out, out[1])[2:], (0.0, 1.0, 1.0, 0.0, 0.0, 0)
            )

    def test_selection_grid(self):
        self.assertEqual([len(list(grid(d))) for d in DENSITY], [27, 36])
        for d in DENSITY:
            hi = [k for k in grid(d) if k[1:] in ("1-0", "1-1", "1-2")]
            self.assertEqual(len(hi), 9)

    def test_joint_guard(self):
        rows = {
            ("relay", d, n, "gap", label): [(0.01 if label == "J" else 0.0,)] * 20
            for d, n, label in product(DENSITY, STOPS, "DTJ")
        }
        self.assertTrue(gate("relay", rows)[0])
        for stop in STOPS:
            rows["relay", "dense", stop, "gap", "J"][0] = (-0.025,)
        passed, summary = gate("relay", rows)
        self.assertTrue(passed)
        self.assertEqual(summary[0][7], 1)
        for j in (1, 2):
            rows["relay", "dense", 96, "gap", "J"][j] = (-0.025,)
        self.assertFalse(gate("relay", rows)[0])
        self.assertEqual(interval([0.01] * 64, "D")[-1], 1)
        self.assertEqual(interval([-0.0002] * 32 + [0.001] * 32, "T")[-1], 0)
        self.assertEqual(interval([0.01] * 63 + [-0.025], "D")[-1], 0)
        self.assertTrue(math.isclose(0.90**64, 0.001179, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
