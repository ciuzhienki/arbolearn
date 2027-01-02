"""Read both proposals and spend a hard allowance one completed look at a time."""

import gzip
from collections import Counter
from typing import NamedTuple

import stage
from actions import sufficient
from frames import CHECKS, Sample, check_game, games, prefix
from stage import require

CAPS = (8192, 16384)
SERIAL = ("slot", "gap", "wide")
ALL = (*SERIAL, "round")
SIDE = ("subset", "rival")


class Proposal(NamedTuple):
    original: int
    action: int
    gap: int
    checks: tuple
    audit: tuple


class Balance(NamedTuple):
    mask: int
    steps: int
    partial: int
    low: int
    high: int
    looks: int
    pairs: int


def play(tracks, mode, limit):
    """Debit even the final incomplete batch. It yields no decision or new evidence."""
    require(mode in ALL, "order")
    active = [i for i, x in enumerate(tracks) if x.checks]
    if mode in ("gap", "wide"):
        active.sort(key=lambda i: tracks[i].gap, reverse=mode == "wide")
    if mode == "round":
        order = ((i, k) for k in range(len(CHECKS)) for i in active)
    else:
        order = ((i, k) for i in active for k in range(len(CHECKS)))
    mask = used = ns = looks = pairs = 0
    for i, k in order:
        if mask & (1 << i):
            continue
        if used == limit:
            break
        path = tracks[i].checks
        x = path[k]
        before = path[k - 1] if k else Sample(0, 0, 0, (), 0)
        charge = x.steps - before.steps
        time = x.ns - before.ns
        if charge > limit - used:
            return Balance(mask, limit, limit - used, ns, ns + time, looks, pairs)
        used += charge
        ns += time
        looks += 1
        pairs += x.n - before.n
        if sufficient(x):
            mask |= 1 << i
    return Balance(mask, used, 0, ns, ns, looks, pairs)


def inspect(track):
    if not track.checks:
        return 0
    for x in track.checks:
        if sufficient(x):
            return x.steps
    return track.checks[-1].steps


def parse(stream, valid, side, physical, full, rival):
    raw = next(stream)
    a, gap = prefix(raw, 32, 32, valid)
    c = a
    if not a.solved:
        t, _ = prefix(next(stream), 32, 48, valid)
        require(
            0 < t.visits - a.visits and 0 <= t.rows - a.rows <= t.visits - a.visits,
            "tail",
        )
        c = t._replace(ns=t.ns + a.ns, model_ns=t.model_ns + a.model_ns)
    edges = {m: q for m, n, q in (map(int, v.split(":")) for v in raw.split()[9:]) if n}
    other = min(
        (m for m in edges if m != a.move), key=lambda m: (-edges[m], m), default=65
    )
    token, which, ns = next(stream).split()
    require(
        token == "R" and int(ns) >= 0 and int(which) == (other if side else 65), "rival"
    )
    missing = other == 65 or a.move not in edges
    physical.update(
        searches=1,
        visits=c.visits,
        rows=c.rows,
        search_ns=c.ns,
        model_ns=c.model_ns,
        rival_ns=int(ns),
        missing=int(missing),
        tied=int(gap == 0 and not missing),
        duplicate=int(side and other == c.move),
    )
    for dst, p in ((full, c), (rival, a)):
        if dst is not None:
            dst.update(
                visits=p.visits,
                rows=p.rows,
                search_ns=p.ns,
                model_ns=p.model_ns,
                solved=p.solved,
                rival_ns=int(ns) if dst is rival else 0,
            )

    def read(m):
        if m == a.move or m == 65:
            return Proposal(a.move, a.move, gap, (), ())
        return Proposal(
            a.move, m, gap, games(stream, 0, physical), games(stream, 1, physical)
        )

    primary = read(c.move)
    direct = (primary if other == c.move else read(other)) if side else None
    return primary, direct


def load(path, salt, panel, seen, physical):
    with gzip.open(path / f"{panel}.txt.gz", "rt", encoding="ascii") as stream:
        for i, batch in enumerate(stage.blocks(panel, salt)):
            side = bool(batch[0][-1])
            full = Counter()
            rival = Counter() if side else None
            first = []
            second = []
            for job in batch:
                valid = check_game(next(stream), job[0], seen, physical)
                x, y = parse(stream, valid, side, physical, full, rival)
                first.append(x)
                if side:
                    second.append(y)
            yield i, first, second, full, rival
        require(next(stream, None) is None, "extra record")
