"""Synthetic tests without archived data. Optionally exercise a built worker."""

import argparse
import itertools
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from analysis import compare, critical, development, harm
from evidence import Arc, Pick, Trace, normalized, rank, tree_record, visits
from panels import Setting, read
from review import SYNTHETIC, evidence
from world import World, arc, routes

WORKER = None


def fixture(available):
    for t, i, p, v, b in itertools.product(
        "LF", range(32), range(2), range(2), (32, 128)
    ):
        leaders = (0, 1) if i < available else (0,)
        pick = Pick({"ON": 0, "PN": int(i < available)}, (), 1, leaders=leaders)
        yield Setting(t, i, p, v, b, {0: -1, 1: 1}, {"T16": pick})


class Tests(unittest.TestCase):
    def test_ceiling(self):
        self.assertFalse(development(list(fixture(3)))[0])
        data = list(fixture(4))
        self.assertTrue(development(data)[0])
        block = [s for s in data if s.task == "F"]
        mean, _, wins, losses, p = compare(block, None, "T16")
        self.assertEqual((mean, wins, losses, p), (0.125, 4, 0, 0.125))
        self.assertAlmostEqual(critical(), 3.153366255, places=8)
        loss, gain, rates = harm(block, None, "T16")
        self.assertEqual((len(loss), len(gain), rates[-2]), (0, 4, 32))
        block[0].y = {0: 1, 1: 0}
        self.assertEqual(harm(block, None, "T16")[0], set())
        block[0].y[1] = -1
        self.assertEqual(harm(block, None, "T16")[0], {0})

    def test_priority(self):
        for n in range(1, 17):
            weights = {i: 16 >> min(i, 4) for i in range(n)}
            stored = normalized(weights)
            self.assertEqual(len({stored[k] / x for k, x in weights.items()}), 1)
        order = [SimpleNamespace(action=i, prior=2) for i in (1, 0)]
        self.assertEqual(rank(order, {0: 3, 1: 3}, 1), 1)
        order[0].prior = 4
        self.assertEqual(rank(order, {0: 4, 1: 3}, 1), 0)
        self.assertEqual(rank(order, {0: 4, 1: 3}, 0.5), 1)

    def test_halving(self):
        self.assertEqual(visits(16, 32), [1] * 8 + [2] * 4 + [4] * 4)
        self.assertEqual(visits(16, 128)[-2:], [30, 30])
        self.assertEqual(visits(6, 32)[-2:], [12, 13])

    def test_route(self):
        points = [(1, 0), (2, 0), (0, 4), (1, 5), (0, 0)]
        d = [[arc(x, y) for y in points] for x in points]
        weights = [1, 3, 9, 8]
        best = dict.fromkeys(range(4), -1000)
        for order in itertools.permutations(range(4)):
            t = cost = 0
            prev = 4
            for a in order:
                t += d[prev][a]
                cost += weights[a] * t
                prev = a
            best[order[0]] = max(best[order[0]], -cost)
        self.assertEqual(routes(d, weights), best)

    def test_clocks(self):
        a = "C L 0 0 1 2 3\nS T16 work 1 2 3 4 5 6 ext path pick q tree\nD Z 0 work 1\n5 answers\n"
        b = "C L 0 0 1 2 8\nS T16 work 9 9 9 9 9 9 ext path pick q tree\nD Z 0 work 8\n6 answers\n"
        self.assertEqual(list(evidence(a)), list(evidence(b)))
        for field in ("work", "ext", "path", "pick", "q", "tree", "answers"):
            self.assertNotEqual(
                list(evidence(a)), list(evidence(b.replace(field, "-")))
            )

    def test_worker(self):
        if not WORKER:
            # Following the only child can lose a better plan at the parent.
            trace = Trace(World("L", 0), 0, 0, "T16", "")
            trace.sigma = 1
            leaf = Arc(1, 1, 1, -20, 0, -20, 0, False, [])
            branch = Arc(0, 1, 2, -15, 0, -10, 0, False, [leaf])
            self.assertEqual(trace.subtree(branch), (-15, -20, -15, -20, -10, -20))
            return
        search, labels = [
            subprocess.check_output([WORKER, mode], input=SYNTHETIC).decode()
            for mode in ("search", "labels")
        ]
        data, _ = read(search, labels, SYNTHETIC.decode().splitlines())
        self.assertEqual(len(data), 16)
        entry = next(s.split() for s in search.splitlines() if s.startswith("S "))
        for field in (2, 9, 10, 11, 13):
            wrong = entry.copy()
            wrong[field] = "0,0,0,0" if field in (2, 9) else wrong[field][:-1]
            with self.assertRaises(ValueError):
                tree_record(World("L", 0), wrong, 0, 0, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    WORKER = parser.parse_args().worker
    unittest.main(argv=["test_promises"])
