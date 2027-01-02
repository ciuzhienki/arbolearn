"""No search, application data, or measured clocks are needed for these checks."""

import unittest

import decode as d
import readout as r


def raw(first, pattern, order, lookup=100, model=17, release=5):
    def ids(rows):
        return ",".join(map(str, rows))

    data = []

    def add(*fields):
        data.append("\t".join(map(str, fields)))

    def clocks(case, budget, bits, words):
        add("report", case, budget, bits, words, "0" * 16)
        direct = case in ("teacher", "lookup")
        for i, arm in enumerate(d.sequence(bits, (case, budget))):
            role = order[int(arm == "Y")]
            price = 80 if role == "b" and case in ("one", "teacher", "cycle") else 100
            if case == "lookup":
                price = lookup
            prepare, finish = (5, 5) if direct else (0, 0)
            if i >= 2 and (i - 2) % 18 in (0, 9):
                price = 500
            add(
                "time",
                case,
                budget,
                i,
                arm,
                prepare,
                price - prepare - finish,
                finish,
                release if case == "teacher" and role == "b" else 5,
            )

    add("panel", 3, first, pattern)
    add("model", model, 21, ids(d.LIVE))
    policy = {state: 1 for state in d.LIVE}
    waves = d.replay(first, policy)
    n = 31920 - 4 * sum(w[2].count("1") for w in waves)
    add("pack", "teacher", 13, 13)
    clocks("teacher", 32, pattern, n)
    for j, w in enumerate(waves):
        add("wave", j, *w)
    for state, action in policy.items():
        add("label", state, action)
    seen = {int(c, 16) for w in waves for c in w[0]}
    add("missing", ids(sorted(set(d.LIVE) - seen)))
    add("pack", "lookup", 13, 13)
    clocks("lookup", 32, pattern, n)
    add("pack", "wide", 33, 33)
    add("pack", "narrow", 22, 22)
    for j, (case, roots) in enumerate(d.layout(first).items(), 1):
        add("roots", *case, ids(roots))
        bits = ((pattern >> j) | (pattern << (64 - j))) & d.MASK
        clocks(*case, bits, (21 if case[0].startswith("narrow") else 133) * len(roots))
    return ("\n".join(data) + "\n").encode()


def synthetic(**options):
    return {
        (p, o): d.parse(raw(i, j, o, **options), i, j, o)
        for pos, p in enumerate(d.PANELS)
        for i, j in [(37 + pos * 1000, 153 + 3 * pos)]
        for o in d.ORDERS
    }


def verdict(fake):
    lines = r.summary(fake)["decision.tsv"].splitlines()
    return dict(zip(lines[0].decode().split(), map(int, lines[1].split()), strict=True))


class Checks(unittest.TestCase):
    def test_panel(self):
        fake = synthetic()
        outputs = r.summary(fake)
        self.assertEqual(
            outputs["decision.tsv"].splitlines()[1].split()[:14],
            b"13 13 13 13 0 3 1 1 1 1 1 1 1 1".split(),
        )
        self.assertEqual(len(outputs["process.tsv"].splitlines()), 417)
        for panel in fake.values():
            self.assertGreater(panel.total_ns(), 1142 * 80)
            a, b = r.costs(panel, ("teacher", 32))
            self.assertEqual((a.warm, b.warm), (800, 640))
            self.assertEqual((a.sham, b.sham), (1, 1))
            self.assertEqual((b.first_release, b.warm_release), (5, 40))
            self.assertEqual(b.total, 17 * 80 + 2 * 500 + 19 * 5)
            late = panel.roots["late", 2]
            self.assertEqual(late[:31], late[32:63])
            self.assertEqual((len(set(late[:63])), len(set(late))), (32, 33))
            for n in (8, 64):
                self.assertEqual(len(set(panel.roots[f"narrow{n}", 2])), n)
            self.assertEqual(len(panel.trials["tiny", 2].times), 290)
            self.assertEqual(len(panel.trials["rare", 2].times), 74)
            self.assertEqual(r.costs(panel, ("narrow8", 2))[0].warm, 6400)
            self.assertEqual(b.phases, (40, 560, 40))
            self.assertEqual(
                r.work(panel, ("pairs", 32)), (1, 64, 32, 32, 32, 2048, 1024)
            )
            self.assertEqual(
                r.work(panel, ("cycle", 32)), (1, 64, 64, 32, 32, 2048, 1024)
            )
            self.assertEqual(r.work(panel, ("lookup", 32))[-2:], (352, 352))
            for case in (("late", 2), ("rare", 2), ("mask", 32)):
                self.assertEqual(r.work(panel, case)[4], 64)
        del fake["c", "ba"]
        with self.assertRaises(ValueError):
            r.summary(fake)

    def test_application(self):
        cold = verdict(synthetic(model=950))
        self.assertEqual(
            (cold["warm_eligible"], cold["teacher_cold"], cold["eligible"]), (1, 0, 0)
        )
        cheap = verdict(synthetic(lookup=25))
        self.assertEqual(
            (
                cheap["eligible"],
                cheap["lookup_cold"],
                cheap["lookup_warm"],
                cheap["example"],
            ),
            (1, 0, 0, 0),
        )
        expensive = verdict(synthetic(release=50))
        self.assertEqual(
            (
                expensive["warm_eligible"],
                expensive["teacher_cold"],
                expensive["example"],
            ),
            (1, 0, 0),
        )
        fake = synthetic()
        # Keep the teacher fast while removing a gain on the all-equal probe.
        for panel in fake.values():
            panel.trials["one", 32] = panel.trials["pairs", 32]
        outcome = verdict(fake)
        self.assertEqual(
            (outcome["teacher"], outcome["repeated"], outcome["warm_eligible"]),
            (1, 0, 0),
        )

    def test_joint(self):
        rows = [[r.F(9, 10)] * 8 for _ in range(2)]
        rows[0][0] = 1
        self.assertEqual(r.joint(rows, True)[-2:], (7, 1))
        rows[1][1] = 1
        self.assertEqual(r.joint(rows, True)[-2:], (6, 0))
        self.assertEqual(r.joint([[r.F(91, 100)] * 8] * 2, True)[-1], 0)
        self.assertEqual(r.joint([[1] * 8] * 2)[-1], 0)

    def test_corruption(self):
        good = raw(9001, 11, "ba")
        for bad in (
            good[:-1],
            good.replace(b"panel\t3", b"panel\t2"),
            good.replace(b"pack\tnarrow", b"pack\twide"),
            good.replace(b"\t5\t5\n", b"\t5\n", 1),
            good.replace(b"\t168\t0000000000000000", b"\t169\t0000000000000000", 1),
            good + b"extra\n",
            good.replace(b"label\t0\t1", b"label\t0\t2"),
            good.replace(b"wave\t0\t00000000", b"wave\t0\t00000001"),
            good.replace(b"\t0\tX\t", b"\t0\tY\t", 1),
            good.replace(b"0000000000000000", b"a" * 16, 1),
        ):
            self.assertTrue(good != bad, "corruption did not change fixture")
            with self.assertRaises(ValueError):
                d.parse(bad, 9001, 11, "ba")

    def test_link_and_panel(self):
        cases = synthetic()
        trial = cases["a", "ba"].trials["late", 2]
        cases["a", "ba"].trials["late", 2] = trial._replace(report="1" * 16)
        with self.assertRaisesRegex(ValueError, "report changed"):
            r.summary(cases)
        cases["a", "ba"].trials["late", 2] = trial
        for order in d.ORDERS:
            cases["c", order] = cases["a", order]
        with self.assertRaisesRegex(ValueError, "overlap"):
            r.summary(cases)

    def test_gates(self):
        a = r.Clock(100, 100, r.F(1), (), 100)
        b = a._replace(warm=90, first=120)

        def decide(c, reduced=True):
            return r.classify([[(a, c)] * 8, [(a, b)] * 8], reduced)

        self.assertEqual(decide(b)[-1], 1)
        self.assertEqual(decide(b, False)[-1], 0)
        self.assertEqual(decide(b._replace(first=121))[-1], 0)
        self.assertEqual(decide(b._replace(warm=91))[-1], 0)
        self.assertEqual(decide(b._replace(sham=r.F(11, 10)))[-6], 0)


if __name__ == "__main__":
    unittest.main()
