"""Check ordered parent lists, exact occupancy probabilities, and the original search."""

# usage: python3 -BS crates/bench/compare/compute/parallel/potential/replay.py

import sys
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import log, prod

from count import SAFE, Kind, law, score, size
from models import UNIT, close, example, replay, require, shifted


def midpoints(masses, labels):
    """A draw inside the interval of each scripted parent."""
    return [float((sum(masses[:a]) + masses[a] / 2) / sum(masses)) for a in labels]


@cache
def classes(n, weight, select):
    """Independently visit every ordered list. Save a representative of each outcome."""
    sums = defaultdict(F)
    tapes = {}
    for labels in product((0, 1), repeat=n):
        masses = [weight if a == 0 else F(1) for a in labels]
        lists = product(range(n), repeat=n) if select else [tuple(range(n))]
        for parents in lists:
            live = [labels[j] for j in set(parents)]
            key = Kind(n, labels.count(0), live.count(0), live.count(1))
            p = F(1, 2**n)
            if select:
                p *= prod(masses[j] for j in parents) / sum(masses) ** n
            sums[key] += p
            if key not in tapes:
                draws = [0.25 + 0.5 * a for a in labels] + [0.25] * (3 * n)
                if select:
                    draws.extend(midpoints(masses, parents))
                draws.extend([0.25] * n)
                tapes[key] = (draws, parents)
    require(sums == law(n, weight, select=select), n, weight, select)
    return tapes


def instructions(groups, weight, select):
    """The rank of the two surviving arms fixes the order of the second search."""
    first, _ = groups
    second = (1, 0) if score(first) > SAFE else (0, 1)
    draws = []
    parents = []
    for active, group in zip(((0, 1, 2, 3), second), groups, strict=True):
        stream, labels = classes(group.width, weight, select)[group]
        parents.append(labels)
        for action in active:
            if action == 1:
                draws.extend(stream)
            else:
                draws.extend([0.37] * ((5 + int(select)) * group.width))
    return draws, parents, second


def check(table, method, groups, weight, select):
    draws, labels, second = instructions(groups, weight, select)
    result = replay(table, 2, draws, method, select=select)
    require(result.rounds[1].active == second, groups, result.rounds)
    route = (score(groups[0]) + 2 * score(groups[1])) / 3
    require(result.action == int(route > SAFE), result, route)
    for a, value in enumerate((SAFE, route, -1, -2)):
        close(result.q[a], float(value) * UNIT)
    for i, group in enumerate(groups):
        stage = result.rounds[i]
        slot = stage.active.index(1)
        close(stage.values[slot], float(score(group)) * UNIT)
        t = (4 * i + slot) * 5 + 3
        at, row = result.depths[t], result.trace[t]
        require(at.arm == 1 and at.depth == 4 and at.selected == select, at)
        require(row.parents == labels[i], row.parents, labels[i])
        require(at.after_ids == group.live_a + group.live_b, at, group)
        close(at.ess, float(size(group, weight)))
        for a, z in zip(row.root_actions, row.log_weights, strict=True):
            close(z, log(weight) if a == 0 else 0.0)
        for v in row.estimates:
            close(v, 0.0)
        if not select:
            # The direct control evaluates every complete return on the same traces.
            full = result.trace[t + 1].returns
            close(sum(full) / len(full), float(score(group, direct=True)) * UNIT)


def verify():
    cases = 0
    for f, e in product((-2, 0, 2), repeat=2):

        def potential(s, phi=f * UNIT):
            return phi if s == (1, 0) else 0

        table = shifted(example(e), potential)
        for method, power, select in (
            ("raw", -f, True),
            ("centered", -e, True),
            ("normalized", 0, True),
            ("raw", -f, False),
        ):
            weight = F(2) ** power
            for groups in product(*(classes(n, weight, select) for n in (2, 4))):
                check(table, method, groups, weight, select)
                cases += 1
    return cases


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(
            "usage: python3 -BS crates/bench/compare/compute/parallel/potential/replay.py"
        )
    print(verify(), "combinations verified")
