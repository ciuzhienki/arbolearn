"""Small offline checks of the oracle, accounting, and screening rule."""

import math
import unittest
from itertools import product

from analysis import CONTRASTS, Pair, critical, effects, risk
from oracle import START, choose, fixed, legal, move, solve
from plan import BUDGETS, Job
from records import Case, Run, parse


def pair(f, i, b, change):
    job = Job(f"{'ab'[i // 16]}.{f}.{i % 16}", "", ())
    case = Case(job, 10, {0: fixed((0, 10)), 1: fixed((1, 9))}, {}, 0, 0)

    def run(a):
        return Run(a, b, b, 2 * b, 0, "budget", (), (7, 7))

    return Pair(case, ("P+", b, 0), run(int(change > 0)), run(int(change < 0)))


class AxisTests(unittest.TestCase):
    def test_neutral_and_fallback(self):
        self.assertEqual(legal(START, 0), {16: [15], 26: [20], 28: [21]})
        self.assertEqual(move(START, 0, 16, [15]).count(1), 3)
        self.assertEqual(legal(bytes([4]) + bytes(35), 0), {1: (), 6: (), 7: ()})

    def test_tie_conventions(self):
        _, _, labels = solve("4,2,32")
        self.assertEqual(labels[2].reachable, {(0, 2), (2, 2)})
        self.assertEqual((labels[3].first, labels[3].last), ((0, 2), (0.5, 1.5)))
        self.assertEqual(
            choose(0, [labels[2], fixed((1, 0))]).reachable,
            {(1, 0), (2, 2)},
        )

    def test_clock_mask_and_bad_inputs(self):
        job = Job("a.B.0", "1,1,48", ("Z:N:0:0", "T16:N:32:0"))
        raw = (
            b"case\ta.B.0\t1,1,48\t0,0,0;1,1,0\t5\t6\n"
            b"run\ta.B.0\tZ:N:0:0\t0\t0\t1\t0\t0\tdirect\t\t2\t3\n"
            b"run\ta.B.0\tT16:N:32:0\t1\t2\t3\t4\t0\tsolved\t"
            b"0,1,0000000000000000;1,1,3ff0000000000000\t5\t6\n"
        )

        def read(data):
            return parse(data, [job])[1]

        token = read(raw)
        self.assertEqual(token, read(raw.replace(b"\t5\t6", b"\t7\t8")))
        self.assertNotEqual(token, read(raw.replace(b"3ff0", b"3fe0")))
        for bad in [
            raw[:-1],
            raw + raw,
            raw.replace(b"1,1,0\t", b"1,0,0\t"),
            raw.replace(b"solved", b"budget"),
            raw.replace(b"\t2\t3\t4", b"\t2\t4\t4"),
        ]:
            with self.assertRaises(ValueError):
                read(bad)

    def test_severe_is_inclusive(self):
        rows = [pair("B", 0, 32, i) for i in (-1, 0, 1)]
        self.assertEqual(risk(rows)[:9], (3, 2, 2, 1, 1, 1, 1, 1, 0.5))

    def test_quantile(self):
        # Quadrature independent of the recursion in analysis.
        limit = critical()
        steps = 2000
        delta = limit / steps
        c = math.gamma(16) / (math.sqrt(31 * math.pi) * math.gamma(15.5))
        central = (
            2
            * c
            * delta
            * sum((1 + ((i + 0.5) * delta) ** 2 / 31) ** -16 for i in range(steps))
        )
        self.assertAlmostEqual(central, 1 - 0.05 / 21, places=7)

    def test_gate_intersection(self):
        groups = {
            (r, m, f): [
                pair(f, i, b, int((r, m) == ("T16", "P") and i % 2 == 1))
                for i, b in product(range(32), BUDGETS)
            ]
            for (r, m), f in product(CONTRASTS, "RB")
        }

        def verdict(switches=0):
            result, gates = effects(groups, switches, {"R": 1, "B": 1})
            self.assertEqual(len(result.splitlines()), 22)
            return gates.splitlines()[-1].split()[0]

        self.assertEqual(verdict(), "advance")
        self.assertEqual(verdict(1), "stop")
        rows = groups["Range", "N", "B"]
        rows[0] = pair("B", 0, 32, -1)
        self.assertEqual(verdict(), "stop")


if __name__ == "__main__":
    unittest.main()
