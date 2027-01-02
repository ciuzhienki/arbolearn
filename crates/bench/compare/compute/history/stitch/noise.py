# usage: python3 -BS noise.py
"""Post-screen calculation for fixed optimal actions and exact continuation scores."""

import math
import statistics as st
from itertools import product

from design import DISCOUNT, HORIZON, TASKS, offers, require, solve, table


def extend(left, right, future, d):
    """Enumerate two independent, distinct rows with a common future table."""
    p, b, g = left
    q, c, h = right
    for i, j in product((0, 1), repeat=2):
        chance = (p if i else 1 - p) * (q if j else 1 - q)
        for mass, values in future:
            yield chance * mass, (b + i * g + d * values[i], c + j * h + d * values[j])


def statistics(distribution, mean):
    delta = [(p, x - y) for p, (x, y) in distribution]
    require(abs(math.fsum(p for p, _ in delta) - 1) < 1e-12, "total probability")
    require(abs(math.fsum(p * z for p, z in delta) - mean) < 1e-12, "mean")
    var = math.fsum(p * (z - mean) ** 2 for p, z in delta)
    inversion = math.fsum(
        p * (0.5 if abs(z) < 1e-12 else float(z < 0)) for p, z in delta
    )
    return var, inversion


def formula(left, right, values, d, next_variance):
    p, _, x = left
    q, _, y = right
    gap = d * (values[1] - values[0])
    direct = p * (1 - p) * (x + gap) ** 2 + q * (1 - q) * (y + gap) ** 2
    separated = p * (1 - q) + q * (1 - p)
    return direct + d * d * separated * next_variance


def position(task, x):
    reward = list(offers(task, [x]))
    optimal, q = solve(task, table(task, [x]))
    future = [(1.0, (0.0, 0.0))]
    one = future
    values = (0.0, 0.0)
    direct = joint = 0.0
    for stage in reversed(range(HORIZON[task])):
        d = 0.0 if stage == HORIZON[task] - 1 else DISCOUNT[task]
        known = [(1.0, values)]
        selected = []
        for c in (0, 1):
            first = 3 * (2 * stage + c)
            a, b, _ = sorted(range(first, first + 3), key=q.__getitem__, reverse=True)
            selected.append(reward[a])
            if q[a] - q[b] <= 1e-10:
                continue
            for label, samples, nv in (
                ("D", known, 0.0),
                ("T", one, direct),
                ("J", future, joint),
            ):
                raw = extend(reward[a], reward[b], samples, d)
                var, inv = statistics(raw, q[a] - q[b])
                expected = formula(reward[a], reward[b], values, d, nv)
                require(abs(var - expected) < 1e-12, "total variance")
                yield label, var, inv
        one = list(extend(*selected, known, d))
        future = list(extend(*selected, future, d))
        direct = formula(*selected, values, d, 0.0)
        joint = formula(*selected, values, d, joint)
        values = optimal[2 * stage : 2 * stage + 2]
        for outcomes, variance in ((one, direct), (future, joint)):
            check, _ = statistics(outcomes, values[0] - values[1])
            require(abs(check - variance) < 1e-12, "condition contrast")


def main():
    layouts = (0, 0.125, 0.25, 0.75, 1, 0, 0.25, 0.75, 0.875, 1)
    omitted = tuple(k / 32 for k in range(9, 24, 2))
    print("task positions target strict_pairs variance inversion")
    for task in TASKS:
        for name, xs in (("anchors", layouts), ("gap", omitted)):
            values = [r for x in xs for r in position(task, x)]
            for key in "DTJ":
                pairs = [(v, p) for label, v, p in values if label == key]
                var, err = map(st.fmean, zip(*pairs, strict=True))
                print(task, name, key, len(pairs), f"{var:.9f}", f"{err:.9f}")


if __name__ == "__main__":
    main()
