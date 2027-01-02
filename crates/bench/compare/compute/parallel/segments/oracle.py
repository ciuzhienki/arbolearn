"""Run python3 oracle.py PATH_TO_SEGMENTS with Python 3.11 or later.

Supply a trusted CPU executable. Each synthetic input uses one root, a transition budget (one extra credit for the root), and K followed by C.

Only the offset generator follows the worker. We count points individually, recurse in each player's units, and bisect the mass equation with 65 decimal digits.

The table reports absolute errors, choices outside the reference modes, and later tied modes separately. The offset cases measure the error against the original bonus and test the result after rounding the sum to binary64.

These finite examples give no error bound on other inputs or devices.
"""

import argparse
import random
import subprocess
from dataclasses import dataclass
from decimal import Decimal as D
from decimal import localcontext
from itertools import product
from math import isfinite, sqrt
from pathlib import Path


@dataclass
class Case:
    kind: str
    budget: int
    key: int
    c: float
    rows: list

    def text(self, name):
        header = [
            name,
            len(self.rows[0][2]),
            len(self.rows),
            self.budget,
            self.key,
            f"K{self.c}",
        ]
        records = [
            [a, v, *(x for edge in edges for x in edge)] for a, v, edges in self.rows
        ]
        return "".join(" ".join(map(str, row)) + "\n" for row in [header, *records])


def odd(seed, slot):
    # The generator's address is its pre-order index in the recursive tree.
    z = seed ^ ((slot + 1) * 0x9E3779B9 % 2**32)
    for shift, multiplier in ((16, 0x7FEB352D), (15, 0x846CA68B)):
        z = ((z ^ (z >> shift)) * multiplier) % 2**32
    return 2 * (z // 65536) + 1


def allocate(weights, draws, x):
    # Find each individual point, without reusing the kernel boundary formula.
    out = [0] * len(weights)
    total = sum(weights)
    a, top = 0, weights[0]
    for j in range(draws):
        while (x + 131072 * j) * total >= 131072 * draws * top:
            a += 1
            top += weights[a]
        out[a] += 1
    return out


def optimize(q, w, lam):
    total = sum(w)
    prior = [D(x) / total for x in w]
    if max(q) == min(q):
        return prior, q[0]
    # Bisect the original Lagrange multiplier directly in payoff units.
    lo, hi = max(q), max(q) + lam
    for _ in range(132):
        u = (lo + hi) / 2
        mass = sum(lam * p / (u - x) for p, x in zip(prior, q))
        if mass > 1:
            lo = u
        else:
            hi = u
    y = [lam * p / (hi - x) for p, x in zip(prior, q)]
    assert abs(sum(y) - 1) < D("1e-29")
    return y, sum(p * x for p, x in zip(y, q))


def solve(case):
    slot = depth = padded = 0
    root = []

    def visit(s, size, level):
        nonlocal slot, depth, padded
        pos = slot
        slot += 1
        depth = max(depth, level)
        actor, value, edges = case.rows[s]
        sign = 1 - 2 * actor
        if size == 1:
            return sign * D(value)
        n = allocate([e[0] for e in edges], size - 1, odd(case.key, pos))
        q, w, actions = [], [], []
        for i, count in enumerate(n):
            if count:
                weight, nxt, reward = edges[i]
                child = visit(nxt, count, level + 1)
                q.append(
                    sign * D(reward) + (child if case.rows[nxt][0] == actor else -child)
                )
                w.append(weight)
                actions.append(i)
                padded += int(s + 1 == len(case.rows))
        assert slot == pos + size
        y, payoff = optimize(q, w, D(case.c) / D(size - 1).sqrt())
        if not level:
            row = [D(0)] * len(edges)
            for i, p in zip(actions, y):
                row[i] = p
            root.extend([n, row])
        return (sign * D(value) + (size - 1) * payoff) / size

    with localcontext() as ctx:
        ctx.prec = 65
        v = visit(0, case.budget + 1, 0) * (1 - 2 * case.rows[0][0])
        assert slot == case.budget + 1
        return root[0], root[1], v, depth, padded


def samples():
    pad = (1, 0, [(1, 1, 0)] * 2)
    for actor, next_actor, third_actor in product((0, 1), repeat=3):
        yield Case(
            "turn",
            11,
            537,
            0.75,
            [
                (actor, 0.375, [(2, 1, 0.125), (1, 2, -0.25)]),
                (next_actor, -0.125, [(1, 2, 0.25), (1, 1, -0.5)]),
                (third_actor, 0.5, [(2, 0, -0.5), (3, 3, 0.5)]),
                (1, 0, [(1, 3, 0)] * 2),
            ],
        )
    yield Case(
        "mask",
        2,
        0,
        2**0.5,
        [(0, 0, [(5, 1, 0), (3, 1, 0.45), (2, 1, 1)]), (1, 0, [(1, 1, 0)] * 3)],
    )
    key = 0
    for delta in [-1, 0, 1]:
        w = odd(key, 0) + delta
        weights = [w, 32767, 32767, 32767, 32771 - w]
        assert sum(weights) == 131072
        yield Case(
            "boundary",
            1,
            key,
            1,
            [
                (1, 0, [(x, 1, i / 8) for i, x in enumerate(weights)]),
                (0, 0, [(1, 1, 0)] * 5),
            ],
        )
    for budget in [1, 2, 4, 32, 4096]:
        yield Case(
            "max",
            budget,
            2**32 - 1,
            1e-6,
            [(1, 0, [(32767, 1, 0)] * 256), (0, 0.25, [(32767, 1, 0)] * 256)],
        )
    # The first action becomes reachable at 64 draws at the lowest offset.
    wide = [(1, 1, 2**-28)] + [(32767, 1, 0)] * 255
    for budget in [63, 64, 4096]:
        for key in [2107, 9624]:
            yield Case(
                "grid", budget, key, 1e6, [(0, 0, wide), (0, 0, [(1, 1, 0)] * 256)]
            )
    for c, a, key in product([1e-6, 0.125, 1, 1e6], (0, 1), (5, 10)):
        yield Case(
            "sharp", 4096, key, c, [(a, 0, [(32767, 1, 0), (1, 1, 1000000)]), pad]
        )
    for scale in [1, 64, 65536, 1000000]:
        yield Case(
            "offset",
            1024,
            750,
            1e-6,
            [
                (0, 0, [(1, 1, 0), (1, 1, 1.49e-8)]),
                (0, 0, [(32767, 1, scale), (1, 1, scale)]),
            ],
        )
    for c in [4, 5]:
        yield Case("tie", 4, 0, c, [(0, 0, [(3, 1, 0), (c - 3, 1, 6 - c)]), pad])
    yield from random_cases()


def random_cases():
    rng = random.Random(6283419)
    for width in [2, 3, 5, 9, 17, 32, 63, 128, 256]:
        for budget in [1, 2, 3, 7, 15, 31, 64, 128]:
            for mode in ["ordinary", "skew", "floor", "ceiling"]:
                rows = []
                for _ in range(6):
                    edges = []
                    for _ in range(width):
                        w = (
                            rng.randint(1, 50)
                            if mode == "ordinary"
                            else rng.choice([1, 1, 1, 32767])
                        )
                        edges.append(
                            (w, rng.randrange(7), rng.randint(-1000, 1000) / 1024)
                        )
                    rows.append(
                        (rng.randrange(2), rng.randint(-1000, 1000) / 1024, edges)
                    )
                rows.append((0, 0, [(1, 6, 0)] * width))
                c = {"ordinary": 1.0, "skew": 0.25, "floor": 1e-6, "ceiling": 1e6}[mode]
                key = rng.getrandbits(32)
                yield Case(mode, budget, key, c, rows)
                # State potentials shift root value by 1/8 and preserve the policy.
                # Swapping players and negating all payoffs also preserves it.
                if mode == "ordinary":
                    h = [0.125, -0.25, 0.5, -0.375, -0.125, 0.75, 0.0]
                    shift = [
                        (a, v + h[s], [(w, t, r + h[s] - h[t]) for w, t, r in e])
                        for s, (a, v, e) in enumerate(rows)
                    ]
                    swap = [
                        (1 - a, -v, [(w, t, -r) for w, t, r in e]) for a, v, e in rows
                    ]
                    yield Case("shift", budget, key, c, shift)
                    yield Case("swap", budget, key, c, swap)


def offset_probability(gap):
    x = gap * sqrt(1024) / 1e-6
    return 0.5 + x / (2 * (1 + sqrt(1 + x * x)))


def compare(case, result):
    method, action, budget, credits, _, depth, v, counts, pi, padded = result
    row = [float(x) for x in pi.split(",")]
    actual = [int(x) for x in counts.split(",")]
    n, p, value, d, pad = solve(case)
    assert method == f"K{case.c}"
    assert int(budget) == case.budget and int(credits) == sum(n) + 1 == case.budget + 1
    assert int(depth) == d and pad == int(padded)
    assert n == actual and len(row) == len(n)
    assert all((count > 0) == (x > 0) for count, x in zip(n, row))
    assert abs(sum(row) - 1) < 1e-12 and all(x >= 0 and isfinite(x) for x in row)
    assert int(action) == row.index(max(row))
    err = max(float(abs(D(a) - b)) for a, b in zip(row, p))
    dv = float(abs(value - D(float(v))))
    assert dv < 1e-11 * max(1.0, abs(float(value)))
    if case.kind == "grid":
        assert bool(n[0]) == (case.key == 2107 and case.budget >= 64)
    if case.kind == "mask":
        assert n == [1, 1, 0] and abs(row[1] - 0.4874288851825105) < 1e-13
    if case.kind == "offset":
        # Each 512-credit line returns 511 times half its reward. The second gets a bonus.
        assert n == [512, 512] and d == 512
        base = 511 * case.rows[1][2][0][2] / 2
        gap = case.rows[0][2][1][2]
        assert abs(float(p[1]) - offset_probability(gap)) < 1e-14
        rounded = offset_probability((base + gap) - base)
        assert abs(row[1] - rounded) < 1e-11
    else:
        assert err < 1e-11
    # Ignore the last few digits of the reference bisection when counting ties.
    best = max(p)
    ties = [j for j, x in enumerate(p) if best - x < D("1e-25")]
    return err, dv, int(int(action) not in ties), int(int(action) in ties[1:])


def check(binary):
    cases = list(samples())
    source = "".join(c.text(str(i)) for i, c in enumerate(cases))
    output = subprocess.check_output([binary], input=source, text=True)
    stats = {}
    for i, (case, line) in enumerate(zip(cases, output.splitlines(), strict=True)):
        tag, *result = line.split()
        assert int(tag) == i
        try:
            error, dv, changed, tie = compare(case, result)
        except AssertionError as failure:
            failure.add_note(
                f"Input {tag} ({case.kind}), key {case.key}, budget {case.budget}"
            )
            raise
        s = stats.setdefault(case.kind, [0, 0, 0.0, 0.0, 0, 0])
        s[0] += 1
        s[1] += case.budget
        s[2] = max(s[2], error)
        s[3] = max(s[3], dv)
        s[4] += changed
        s[5] += tie
    print(
        "group",
        "cases",
        "transitions",
        "max_policy_error",
        "max_value_error",
        "mode_changes",
        "later_tie",
        sep="\t",
    )
    for name, summary in stats.items():
        print(name, *summary, sep="\t")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", type=Path)
    check(parser.parse_args().segments.resolve(strict=True))
