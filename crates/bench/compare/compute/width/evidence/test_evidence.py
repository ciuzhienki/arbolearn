"""Test budget edges, offline labels, and what can reach the scheduler."""

import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

import ledger
from frames import CHECKS, Sample
from ledger import Audit, Game
from priority import ALL, State, band, choose, demand, freeze, play, train
from review import safety, selected


def observation(n=16, minimum=0, maximum=0):
    hist = (0, 0, 0, minimum, n - minimum - maximum, maximum, 0, 0, 0)
    return Sample(n, n * 50, n * 4, hist, 0)


def samples(hit=512):
    return tuple(
        observation(n, maximum=max(0, n - (hit // 2 if hit > 16 else 0)))
        for n in CHECKS
    )


def fitted():
    data = defaultdict(Counter)
    first = observation(1024, maximum=100)
    for n in (*CHECKS, 512):
        game = Game(0, 1, 0, samples(n), (Audit(first, None),))
        train(data, game)
    return data, freeze(data)[0]


class TestRanking(unittest.TestCase):
    def test_exact_boundaries(self):
        self.assertEqual(band(observation(minimum=2)), 0)
        self.assertEqual(band(observation(minimum=1)), 1)
        self.assertEqual(band(observation()), 2)
        self.assertEqual(band(observation(minimum=2, maximum=3)), 2)
        self.assertEqual(band(observation(maximum=1)), 3)
        self.assertEqual(band(observation(maximum=4)), 4)

    def test_only_surviving_prefixes_and_first_hits(self):
        data, rank = fitted()
        self.assertEqual(data[0, -1, 1]["count"], 6)
        self.assertEqual(data[0, -1, 1]["net"], 100)
        self.assertEqual(data[0, -1, 5]["accepted"], 5)
        self.assertEqual(data[4, -1, 5]["count"], 2)
        self.assertEqual(data[4, -1, 5]["moves"], 2 * 128 * 50)
        self.assertEqual(rank[4, 0, 5], rank[4, -1, 5])
        self.assertEqual(rank[4, 0, 5], rank[4, 2, 5])

    def test_priority_has_no_game_or_audit_input(self):
        opened = {0: State(0, 1, 0), 1: State(7, 1, 3)}
        mark = {(1, 0, 2): 8, (1, 3, 2): 9}
        self.assertEqual(choose(opened, "evidence", 0, 16 * 53, mark), 1)
        self.assertEqual(choose(opened, "evidence", 0, 16 * 53 - 1, {}), 0)
        opened[0] = State(0, 3, 1)
        self.assertEqual(choose(opened, "evidence", 0, 50, {}), 1)

    def test_unfinished_result_is_never_read(self):
        unavailable = SimpleNamespace(steps=333, ns=17)
        for name in ALL:
            result = play([(0, [unavailable])], name, 332, {}, 32)
            self.assertEqual((result.mask, result.partial, result.pairs), (0, 332, 0))
            self.assertEqual((result.low, result.high), (0, 17))

    def test_match_and_exact_cap(self):
        _, rank = fitted()
        pool = [(4, samples()), (2, samples(16)), (3, samples(32)), (7, ())]
        for cap in (0, 1, 799, 800, 801, 1600, 4000, 16384, 100000):
            for name in ALL:
                result = play(pool, name, cap, rank, 32)
                self.assertEqual(result.moves, min(demand(pool), cap))
                self.assertLessEqual(result.low, result.high)
        self.assertEqual(play(pool, "sorted", 800, rank, 32).mask, 2)
        self.assertEqual(play(pool, "sorted", 799, rank, 32).mask, 0)
        self.assertEqual(play(pool, "quota", 800, rank, 32).mask, 0)
        self.assertEqual(play(pool, "round", 1600, rank).mask, 2)
        self.assertEqual(play(pool, "slot", 1600, rank).mask, 0)

    def test_quota_resumes_in_order(self):
        paths = [(3, samples()), (2, samples())]
        order = lambda seq: [v[0] for v in seq.trace]
        self.assertEqual(
            order(play(paths, "quota", 30000, {}, 32)), [0, 0, 1, 1, 0, 0, 0, 1, 1, 1]
        )
        self.assertEqual(
            order(play(paths, "sorted", 30000, {}, 32)), [1, 1, 0, 0, 1, 1, 1, 0, 0, 0]
        )
        self.assertEqual(
            play(paths, "quota", 30000, {}, 256), play(paths, "slot", 30000, {})
        )


class TestLabels(unittest.TestCase):
    def test_training_never_needs_later_audits(self):
        first = "V 1 1024 50000 10 0 0 0 0 1024 0 0 0 0"
        stream = iter((first, "next"))
        x = ledger.audit(stream, 0, False, Counter())
        self.assertEqual(x.first, x.last)
        self.assertEqual(next(stream), "next")
        with self.assertRaises(ValueError):
            ledger.audit(iter((first,)), 1, True, Counter())

    def test_stream_shape_and_tuning_ties(self):
        self.assertEqual(len(next(ledger.blocks("train", {}))[0]), 4)
        self.assertEqual(len(next(ledger.blocks("a", {"a": "0" * 64}))[0]), 6)
        self.assertEqual(set(selected(Counter())[0].values()), {32})

    def test_empty_and_sparse_denominators(self):
        self.assertEqual(safety(Counter(pools=8192))[1:], ("-", 0))
        self.assertEqual(safety(Counter(pools=8192, changed=142))[2], 0)
        self.assertEqual(safety(Counter(pools=8192, changed=143))[2], 1)


if __name__ == "__main__":
    unittest.main()
