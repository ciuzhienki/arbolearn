"""Check counterexamples to timing gates and the complete design with synthetic clocks."""

import unittest
from fractions import Fraction as Q
from itertools import pairwise
from unittest.mock import patch

import panels as p
import results as r

KEYS = {k: p.sha(k.encode()) for k in p.PANELS}


def fake(job, cases):
    family, panel, arm = job
    rows = []
    configs = {p.name(panel, c): c for c in p.configurations(family)}
    for key, args in cases.items():
        config = configs[key]
        layout, w, _, n, _ = config
        *params, seed, mode, order = args[:6]
        digests = [p.roots(w, n, seed), "1" * 16, "9" * 16]
        row = [
            "cell",
            key,
            *params,
            seed,
            mode,
            order,
            p.PLAYERS[layout],
            *args[6:],
            r.tree_bytes(config),
            1,
            2,
            3,
            4,
            5,
            6,
            *digests,
        ]
        rows.append(" ".join(map(str, row)))
        for group in range(17):
            for i in range(4):
                rep, pos = divmod(i, 2)
                slot = (order >> group & 1) ^ rep ^ pos
                name = "AB"[slot]
                ns = 70 if r.eligible(config) and arm[slot] == "b" else 100
                rows.append(
                    f"clock {key} {group} {rep} {pos} {name} {ns if group else 500}"
                )
    return ("\n".join(rows) + "\n").encode()


def trial(ab, ba, aa=Q(1), bb=Q(1), repeat=None):
    series = {k: [[] for _ in p.PANELS] for k in r.METRICS}
    for i in range(32):
        f = ab[i] if isinstance(ab, list) else ab
        data = r.metrics(f, ba, aa, bb) + (repeat or (f, 1 / ba))
        for name, value in zip(r.METRICS, data, strict=True):
            series[name][i // 8].append(value)
    interval = {k: r.bounds(v, k in "PEH") for k, v in series.items()}
    return r.checks(("tag", 4, 32, 1, "T16"), interval)[5:]


class Crossover(unittest.TestCase):
    def test_positions(self):
        for job, cases in p.derive(KEYS).items():
            for params in cases.values():
                word = params[5]
                for j in range(1, 17, 2):
                    bits = [
                        (word >> k & 1) ^ (i // 2) ^ (i % 2)
                        for k in (j, j + 1)
                        for i in range(4)
                    ]
                    self.assertEqual(bits[2] + bits[6], 1, job)
                    for arm in (0, 1):
                        xs = [i + 1 for i, t in enumerate(bits) if arm == t]
                        self.assertEqual(
                            (len(xs), sum(xs), sum(x * x for x in xs)), (4, 18, 102)
                        )

    def test_schedule(self):
        jobs = p.derive(KEYS)
        self.assertEqual(len(jobs), 32)
        for family in p.FAMILIES:
            square = [
                [a for f, m, a in jobs if f == family and m == panel]
                for panel in p.PANELS
            ]
            self.assertTrue(
                all(set(row) == set(p.ARMS) for row in zip(*square, strict=True))
            )
            self.assertEqual(
                len({(a, b) for row in square for a, b in pairwise(row)}), 12
            )
        with self.assertRaises(ValueError):
            p.derive(KEYS | {"d": KEYS["a"]})

    def test_ratio(self):
        f, r_, _, _, position, effect, h = r.metrics(
            Q(9, 10), Q(10, 9), Q(101, 100), Q(99, 100)
        )
        self.assertEqual(
            (f, r_, position, effect, h),
            (Q(9, 10), Q(9, 10), 1, Q(81, 100), Q(10, 11) ** 2),
        )
        self.assertEqual(trial(Q(19, 20), Q(20, 19))[4], 0)
        self.assertEqual(trial(Q(94, 100), Q(100, 94))[4], 1)
        self.assertEqual(trial(Q(94, 100), Q(100, 94), repeat=(Q(1), Q(1)))[4], 0)
        self.assertEqual(trial(Q(21, 20), Q(1))[2], 0)
        self.assertEqual(trial(Q(9, 10), Q(10, 9), Q(51, 50))[1], 0)
        self.assertEqual(trial(Q(9, 10), Q(10, 9), Q(1021, 1000))[1], 1)

    def test_carryover(self):
        for pair in ("ab", "ba"):
            clocks = []
            word = 0xAAAA
            last = None
            for group in range(17):
                for position in range(4):
                    turn, place = divmod(position, 2)
                    side = ((word >> group) & 1) ^ turn ^ place
                    code = pair[side]
                    ns = 112 if last == "b" and code == "a" else 100
                    last = code
                    clocks.append(f"clock k {group} {turn} {place} {'AB'[side]} {ns}")
            for block in r.timings(iter(clocks), "k", word):
                self.assertLess(block[pair.index("b")] / block[pair.index("a")], 0.95)
                self.assertEqual(block[2:], (100, 100))

    def test_bad_panel(self):
        self.assertEqual(trial([Q(13, 10)] * 5 + [Q(1)] * 27, Q(1))[2], 0)
        self.assertEqual(trial([Q(99, 100)] * 5 + [Q(9, 10)] * 27, Q(10, 9))[4], 0)
        a, b = Q(9, 10), Q(1)
        values = [[a * a] * 4 + [b * b] * 4] * 4
        bounds = r.bounds(values, True)
        self.assertFalse(bounds.roots_below(Q(19, 20)))
        self.assertTrue(bounds.roots_below(Q(19, 20) + Q(1, 10**30)))

    def test_records(self):
        jobs = p.derive(KEYS)
        payload = {job: fake(job, cases) for job, cases in jobs.items()}
        job = next(iter(jobs))
        with patch.object(p, "load", return_value=p.commitment(KEYS)):
            tables = r.analyze(KEYS, payload)
        self.assertEqual(
            tables["decision.tsv"].splitlines()[1].split(),
            b"768 48 32 32 0 0 0 2 4 0 0 1".split(),
        )
        raw = payload[job]
        for damaged in (
            raw[:-35],
            raw.replace(b" 0 0 0 ", b" 0 0 1 ", 1),
            raw + b"extra\n",
        ):
            with self.assertRaises(ValueError):
                r.parse(*job[:2], jobs[job], damaged)


if __name__ == "__main__":
    unittest.main()
