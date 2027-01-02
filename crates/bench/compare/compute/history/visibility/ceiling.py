# usage: python3 -BS ceiling.py
"""Revisit the published first-policy laws with exact within-episode memory."""

import sys
from fractions import Fraction as Q
from itertools import product
from math import lcm

ACTIONS = range(3)
BITS = (0, 1)
PREFIXES = tuple(product(BITS, repeat=2))


def law(task, x, t, s, a):
    """Source probability, payment at zero, payment at one, all before discount."""
    if task == "recovery":
        p = 1 - (1 - Q(50 + 35 * s, 100) / (1 + 2 * x * x)) * Q(3, 5) ** a
        return p, -18 * a, 100 - 18 * a
    if task == "throughput":
        p = Q(60 + 30 * s, 100) / (1 + x) ** a
        high = 16 * a - 6 * (a == 2) + 20 * s
        return p, high - 25 * (1 + t), high
    if task == "buffer":
        p = Q(1, 100) * (6 + 12 * s, 8 + 68 * s + 12 * x, 55 + 15 * s + 25 * x)[a]
        y = (s * (12 + 18 * t) - 24 * (1 - s), 2 * s, -9 - 10 * s)[a]
        return p, y, y
    raise ValueError(task)


def integers(task, x):
    """Scale each probability and expected payment in cents to denominator d."""
    entries = {}
    for t, s, a in product(ACTIONS, BITS, ACTIONS):
        p, low, high = law(task, x, t, s, a)
        for z, q in enumerate((p, (1 + 8 * p) / 10)):
            entries[t, s, a, z] = low + (high - low) * q, 1 - q, q
    d = lcm(*(q.denominator for row in entries.values() for q in row))
    return d, {k: tuple(int(d * q) for q in row) for k, row in entries.items()}


def coordinate(task, x):
    d, entries = integers(task, x)
    end = [[tuple(entries[2, s, a, z][0] for z in BITS) for a in ACTIONS] for s in BITS]
    best = {}
    # The first policy sees the initial condition. At stage one, allow all four prefixes.
    for start in product(ACTIONS, repeat=2):
        first = 400 * d * d * sum(entries[0, s, start[s], z][0] for s, z in PREFIXES)
        tail = {}
        for i, (s, t) in enumerate(PREFIXES):
            for a in ACTIONS:
                mass = [entries[0, s, start[s], z][1 + t] for z in BITS]
                row = [entries[1, t, a, z] for z in BITS]
                second = 380 * d * sum(mass[z] * row[z][0] for z in BITS)
                flow = tuple(mass[z] * row[z][y + 1] for y, z in PREFIXES)
                tail[i, a] = second, flow
        for pick in product(ACTIONS, repeat=4):
            partial = first + sum(tail[i, a][0] for i, a in enumerate(pick))
            rows = [tail[i, a][1] for i, a in enumerate(pick)]
            # A group of prefixes has to use one final action per observed condition.
            masses = [(0, 0, 0, 0)]
            for row in rows:
                masses += [
                    tuple(v + w for v, w in zip(group, row, strict=True))
                    for group in masses
                ]

            def final(m):
                return sum(
                    max(r * m[2 * y] + s * m[2 * y + 1] for r, s in end[y])
                    for y in BITS
                )

            v = [final(m) for m in masses]
            choices = {
                "full": v[1] + v[2] + v[4] + v[8],
                "bit": max(v[i] + v[15 - i] for i in range(8)),
                "initial": v[3] + v[12],
                "previous": v[5] + v[10],
                "last_pair": sum(
                    v[i + j] if pick[t] == pick[t + 2] else v[i] + v[j]
                    for t, (i, j) in enumerate(((1, 4), (2, 8)))
                ),
            }
            if pick[:2] == pick[2:]:
                choices["common"] = v[15]
            for key, score in choices.items():
                candidate = partial + 361 * score
                best[key] = max(best.get(key, candidate), candidate)
    return {k: Q(v, 4 * 100 * 400 * d**3) for k, v in best.items()}


def report():
    yield (
        "task",
        "common",
        "previous_gain",
        "last_pair_gain",
        "initial_gain",
        "bit_gain",
        "full_gain",
        "sites",
    )
    for task in ("recovery", "throughput", "buffer"):
        rows = [coordinate(task, Q(k, 16)) for k in range(1, 16, 2)]
        for row in rows:
            if not (
                row["common"] <= row["previous"] <= row["last_pair"] <= row["full"]
                and row["common"] <= row["initial"] <= row["bit"] <= row["full"]
            ):
                raise ValueError("policy inclusion violated")
        mean = {key: sum(row[key] for row in rows) / 8 for key in rows[0]}
        labels = ("previous", "last_pair", "initial", "bit", "full")
        scores = [mean["common"], *(mean[key] - mean["common"] for key in labels)]
        yield (
            task,
            *(f"{float(v):.10f}" for v in scores),
            sum(row["common"] < row["full"] for row in rows),
        )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS ceiling.py")
    for row in report():
        print(*row, sep="\t")
