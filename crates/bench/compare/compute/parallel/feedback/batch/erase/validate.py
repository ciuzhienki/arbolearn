"""Check all ordered masses, derivatives, and variance reductions against full assignments."""
# usage: python3 -BS validate.py

import sys
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import chain, pairwise, permutations
from pathlib import Path
from statistics import median

from cuts import fill, gaps
from estimate import combine, unordered, update
from oracle import cases, collect, moments, require
from terminal import histogram
from terminal import moments as occupied

# isort: split
from absorb import flow, target
from scan import paired

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coupled"))
from support import phi


def compare(case, stats):
    c, k, lo, hi, m, x = case
    total = sum(c)
    assignments, tables = collect(case)
    fine, uncut, support, ordered, sets = tables
    stats["assignments"] += assignments

    def paid(order):
        return tuple({i: z[i] for i in order} for z in (c, m, x))

    def check(name, obs, seq, p, weights, y=None):
        chance, edges = obs
        require(p == chance, (name, seq, "probability", p, chance))
        require(
            all(edges.get(ij, 0) == p * weights[ij] for ij in permutations(seq, 2)),
            (name, seq, "edges"),
        )
        _, left, right = paid(seq)
        direct = flow(m, x, edges, k)
        if y is None:
            require(sum(weights.values()) == k * (k - 1), (name, "all pairs"))
            y = update(k, weights, left, right)
        require(set(seq) == y.keys() and sum(y.values()) == 0, (name, "slots"))
        require(
            all(z == p * y.get(i, 0) for i, z in enumerate(direct)), (name, "gradient")
        )
        stats[name] += 1

    @cache
    def boundaries(head, tail, naive=False):
        counts, a, b = paid(head + tail)
        return gaps(total, counts, lo, hi, k, head, tail, a, b, uniform=naive)

    @cache
    def terminal(head):
        return occupied(total, paid(head)[0], k, head)

    @cache
    def conditional(head, tail):
        rest, raw = boundaries(head, tail)
        weights = fill(raw, head + tail, terminal(head))
        return rest, weights

    for record, obs in fine.items():
        ends, blocks = record
        seq = tuple(sorted(set(ends))) + tuple(chain.from_iterable(blocks))
        counts, a, b = paid(seq)
        p, weights, y = paired(total, counts, lo, hi, record, a, b)
        check("fine", obs, seq, p, weights, y)

    for (ends, tail), obs in uncut.items():
        head = tuple(sorted(set(ends)))
        seq = head + tail
        rest, raw = boundaries(head, tail)
        h = histogram(total, paid(head)[0], ends)
        check("uncut", obs, seq, h[0] * rest, fill(raw, seq, h))

    controls = {name: [F(0)] * len(c) for name in ("iid", "uniform", "replace")}
    truth = target(c, m, x)

    def add(name, risk, p):
        for i, v in enumerate(risk):
            controls[name][i] += p * v

    for (head, tail), obs in support.items():
        seq = head + tail
        t = terminal(head)
        rest, weights = conditional(head, tail)
        check("support", obs, seq, t[0] * rest, weights)
        for name in ("iid", "uniform"):
            _, raw = boundaries(head, tail, name == "uniform")
            naive = fill(raw, seq, t, independent=name == "iid")
            add(name, flow(m, x, naive, k), obs[0])

    for seq, obs in ordered.items():
        counts, a, b = paid(seq)
        p, w = combine(total, counts, k, lo, hi, seq, a, b, conditional)
        check("order", obs, seq, p, w)

    for seq, obs in sets.items():
        counts, a, b = paid(seq)
        p, w = unordered(total, counts, k, lo, hi, a, b)
        check("set", obs, seq, p, w)
        answer = truth if len(seq) == sum(bool(v) for v in c) else flow(m, x, w, k)
        add("replace", answer, p)

    for name, y in controls.items():
        if tuple(y) != truth:
            stats["biased " + name] += 1

    risks = [moments(t, case, phi) for t in tables]
    for r, s in pairwise(risks):
        require(r[0] >= s[0] >= 0 and r[1] >= s[1] >= 0, ("risk order", risks))
    for f in (conditional, boundaries, terminal):
        f.cache_clear()
    return risks


def run():
    stats = Counter()
    rows = []
    for n, case in enumerate(cases()):
        try:
            rows.append(compare(case, stats))
        except Exception:
            print(n, case, flush=True)
            raise
        if n % 200 == 0:
            print(n, flush=True)
    print("fixtures", len(rows), dict(stats))
    require(
        all(stats["biased " + name] for name in ("iid", "uniform", "replace")),
        "controls",
    )
    for j in range(2):
        for a, b in [(0, 1), (1, 2), (2, 3), (0, 3), (3, 4)]:
            rel = [p[b][j] / p[a][j] for p in rows if p[a][j]]
            strict = sum(r < 1 for r in rel)
            print(
                j,
                a,
                b,
                len(rel),
                strict,
                len(rows) - strict,
                *map(float, (min(rel), median(rel), max(rel))),
            )
            if a == 0 and b == 3:
                require(strict > 0, "gain")


if __name__ == "__main__":
    run()
