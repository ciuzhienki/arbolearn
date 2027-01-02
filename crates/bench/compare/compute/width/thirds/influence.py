"""Post hoc upper bounds for the observations and slots that can affect a B3 pick."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import ceil
from statistics import fmean
from typing import NamedTuple

from collect import require
from oracle import thirding


class Origin(NamedTuple):
    slots: frozenset
    rows: frozenset


class Footprint(NamedTuple):
    touched: int
    level: int
    birth: int
    origin: Origin


@lru_cache(maxsize=2)
def footprint(budget):
    """Propagate every member's history through both branches of each comparison."""
    frontier = {}
    newest = {}
    base = 1.7281632013
    spent = touched = 0
    while spent < budget:
        for source in sorted(frontier, reverse=True):
            level, side = source
            up = (level + 1, 0)
            across = (level, side + 1)
            if len(frontier[source]) != 3 or any(
                len(frontier.get(k, ())) >= 3 for k in (up, across)
            ):
                continue
            box = frontier.pop(source)
            candidates = frozenset.union(*(x.slots for x in box))
            evidence = frozenset.union(*(x.rows for x in box))
            before = Origin(candidates, evidence)
            frontier.setdefault(across, []).append(before)
            extra = ceil(base ** (level + 1))
            votes = evidence.union(range(spent + 1, spent + extra + 1))
            frontier.setdefault(up, []).append(Origin(candidates, votes))
            promoted = Footprint(touched, level + 1, spent, before)
            newest[up] = promoted
            spent += extra
            if spent >= budget:
                break
        start = frontier.setdefault((0, 0), [])
        if spent < budget and len(start) < 3:
            spent += 1
            start.append(Origin(frozenset({touched}), frozenset({spent})))
            touched += 1
    top = max(key for key, items in frontier.items() if items and key[1] == 0)
    require(
        spent == budget and len(frontier[top]) == 1 and top[0] > 0,
        "requires a sole promoted finalist",
    )
    entry = newest[top]
    return Footprint(touched, entry.level, entry.birth, entry.origin)


def intervene(trace, scale, origin):
    """Alter every draw outside the bound. Allow later queries to change."""
    sums = Counter()
    counts = Counter()
    t = 0

    def take(i):
        nonlocal t
        j, x = trace[t]
        t += 1
        if t in origin.rows:
            require(i == j, "a query in the history changed")
        else:
            x = scale if 2 * x <= scale else 0
        counts[i] += 1
        sums[i] += x

    def rank(i):
        return -Fraction(sums[i], counts[i]), i

    return thirding(len(trace), take, rank)


def diagnostic(b, rec, histories):
    _, _, scale, den, _, labels, _ = rec
    trace, chosen = histories[b, "B3"]
    _, other = histories[b, "Matched"]
    support = footprint(b)
    origin = support.origin
    require(
        chosen in origin.slots and len({i for i, _ in trace}) == support.touched,
        "support",
    )
    require(intervene(trace, scale, origin) == chosen, "changed B3 recommendation")
    seen = max(labels[i] for i, _ in trace)
    allowed = max(labels[i] for i in origin.slots)
    late = other not in origin.slots
    severe = 10 * (labels[other] - labels[chosen]) > den
    return (
        int(allowed < seen),
        (seen - allowed) / den,
        (allowed - labels[chosen]) / den,
        int(late),
        int(late and severe),
        int(not late and severe),
    )


def rows(data):
    for (task, b), records in sorted(data.items()):
        touched, level, birth, origin = footprint(b)
        require(
            origin.slots == frozenset(range(len(origin.slots))), "noncontiguous support"
        )
        missed, gap, remaining, late, lost, early = zip(*records, strict=True)
        yield [
            task,
            b,
            len(records),
            touched,
            level,
            birth,
            len(origin.slots),
            len(origin.rows),
            max(origin.rows),
            sum(missed),
            fmean(gap),
            fmean(remaining),
            sum(late),
            sum(lost),
            sum(early),
        ]
