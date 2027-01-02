"""Rebuild root paths with scalar rules and validate search and game counts."""

import gzip
from dataclasses import dataclass
from typing import NamedTuple

from jobs import PANELS, blocks, require

BUDGETS = (32, 64)
CHECKS = (16, 32, 64, 128, 256)
AUDIT = (1024, 4096, 16384, 65536)
DIRECTIONS = tuple((i, j) for i in range(-1, 2) for j in range(-1, 2) if i or j)


def flips(a, own, opp):
    if a in own or a in opp:
        return set()
    result = set()
    for dr, dc in DIRECTIONS:
        r, c = divmod(a, 8)
        ray = []
        while True:
            r += dr
            c += dc
            if not (0 <= r < 8 and 0 <= c < 8):
                break
            z = r * 8 + c
            if z not in opp:
                if z in own:
                    result.update(ray)
                break
            ray.append(z)
    return result


def check_game(line, identity, seen, cost):
    tag, raw_key, *fields = line.split()
    steps, draw_ns, own, opp, legal, *moves = map(int, fields)
    require(tag == "G" and int(raw_key) == identity, "job order")
    require(steps >= len(moves) and draw_ns > 0, "draw work")
    a, b = {28, 35}, {27, 36}
    for mv in moves:
        require(0 <= mv <= 64 and len(a | b) < 40, "draw length or square")
        if mv == 64:
            require(not any(flips(i, a, b) for i in range(64)), "pass while mobile")
        else:
            turned = flips(mv, a, b)
            require(turned, "illegal placement")
            a.update(turned, {mv})
            b.difference_update(turned)
        a, b = b, a
    require(len(a | b) == 40 and legal.bit_count() >= 2, "wrong midgame")
    require(own == sum(1 << k for k in a) and opp == sum(1 << k for k in b), "board")
    valid = {j for j in range(64) if flips(j, a, b)}
    require(legal == sum(1 << k for k in valid), "legal actions")
    board = own, opp, len(moves) % 2
    cost.update(roots=1, draw_steps=steps, draw_ns=draw_ns, repeats=int(board in seen))
    seen.add(board)
    return valid


class End(NamedTuple):
    visits: int
    rows: int
    move: int
    solved: int
    ns: int
    model_ns: int


def prefix(line, b, target, valid):
    tag, *parts = line.split()
    budget, cap, visits, rows, action, solved, ns, model_ns = map(int, parts[:8])
    require(tag == "P" and (budget, cap) == (b, target), "wrong search")
    require(action in valid and solved in (0, 1), "move or stop")
    require((0 < visits <= cap if solved else visits == cap), "invalid visit count")
    require(1 <= rows <= visits + 1 and 0 <= model_ns <= ns and ns > 0, "search work")
    p = End(visits, rows, action, solved, ns, model_ns)
    edges = [tuple(map(int, field.split(":"))) for field in parts[8:]]
    if target != b:
        require(not edges, "extra scores")
        return p, None
    require(
        len(edges) == len(valid) and {z for z, _, _ in edges} == valid, "wrong edge set"
    )
    require(sum(n for _, n, _ in edges) == visits, "visit sum")
    q = {}
    for z, n, val in edges:
        if n == 0:
            require(val == -2000000, "unvisited estimate")
        else:
            require(n > 0 and abs(val) <= 1000000, "estimate or visits")
            q[z] = val
    rivals = [score for z, score in q.items() if z != action]
    return p, abs(q[action] - max(rivals)) if rivals and action in q else 0


def total(hist):
    return sum((j % 3 - j // 3) * value for j, value in enumerate(hist))


def status(score, n):
    """Return 1 for severe, -1 for clear and zero for an unresolved audit."""
    d = 4 * score + n
    if d * d <= 16 * 176 * n:
        return 0
    return 1 if d < 0 else -1


class Sample(NamedTuple):
    n: int
    steps: int
    ns: int
    counts: tuple
    severity: int

    @property
    def net(self):
        return total(self.counts)


def games(stream, kind, cost):
    counts = [0] * 9
    n = steps = ns = 0
    out = []
    for cap in AUDIT if kind else CHECKS:
        tag, *raw = next(stream).split()
        which, stop, moves, elapsed, *h = map(int, raw)
        require(tag == "V" and which == kind and stop == cap, "batch order")
        require(len(h) == 9 and min(h) >= 0 and sum(h) == stop - n, "bad outcomes")
        require(
            6 * (stop - n) <= moves <= 100 * (stop - n) and elapsed > 0, "pair work"
        )
        steps += moves
        ns += elapsed
        n = stop
        counts = [a + b for a, b in zip(h, counts, strict=True)]
        flag = status(total(counts), n) if kind else 0
        out.append(Sample(n, steps, ns, tuple(counts), flag))
        if flag:
            break
    stage = ("verify", "uniform", "corners")[kind]
    cost.update({stage + "_pairs": n, stage + "_steps": steps, stage + "_ns": ns})
    return tuple(out)


@dataclass(frozen=True)
class Run:
    base: End
    end: End
    gap: int
    checks: tuple
    audit: tuple

    @property
    def proposed(self):
        return self.base.move != self.end.move


def read_run(stream, b, valid, cost):
    base, gap = prefix(next(stream), b, b, valid)
    end = base
    if not base.solved:
        tail, _ = prefix(next(stream), b, 3 * b // 2, valid)
        require(
            0 < tail.visits - base.visits
            and 0 <= tail.rows - base.rows <= tail.visits - base.visits,
            "resume",
        )
        end = tail._replace(
            ns=tail.ns + base.ns, model_ns=tail.model_ns + base.model_ns
        )
    changed = base.move != end.move
    cost.update(
        searches=1,
        visits=end.visits,
        rows=end.rows,
        solved=end.solved,
        proposals=int(changed),
        search_ns=end.ns,
        model_ns=end.model_ns,
    )
    checks, audit = (), ()
    if changed:
        checks = games(stream, 0, cost)
        audit = tuple(games(stream, k, cost) for k in (1, 2))
    return Run(base, end, gap, checks, audit)


def load(path, salt, panel, seen, work):
    with gzip.open(path / f"{panel}.txt.gz", "rt", encoding="ascii") as stream:
        for i, jobs in enumerate(blocks(salt, PANELS[panel])):
            pool = {b: [] for b in BUDGETS}
            for job in jobs:
                valid = check_game(next(stream), job[0], seen, work[panel, 0])
                order = BUDGETS[::-1] if job[-1] else BUDGETS
                for b in order:
                    pool[b].append(read_run(stream, b, valid, work[panel, b]))
            yield i, pool
        require(next(stream, None) is None, "extra observation")
