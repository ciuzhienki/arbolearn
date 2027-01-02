"""Validate block boundaries and expose only a cue and paid evidence to each veto."""

from typing import NamedTuple

import front
from frames import Sample, total

require = front.require
LAWS = ("uniform", "edge")
PAID = (*LAWS, "split", "adaptive", "cue", "shuffle", "swap")
METHODS = ("base", "tight", *PAID)
LIMITS = (1024, 4096, 16384, 65536, 262144, 1048576)


class History(NamedTuple):
    cue: int
    moves: int
    ns: int


class Block(NamedTuple):
    n: int
    net: int
    partial: int
    ns: int


class Decision(NamedTuple):
    keep: bool
    pairs: int = 0
    partial: int = 0
    edge: int = 0
    ns: int = 0


def history(stream, law, seed, cost):
    tag, *raw = next(stream).split()
    kind, key, mixed, border, ns, *path = map(int, raw)
    require(tag == "H" and (kind, key) == (law, seed), "history order")
    require(
        0 <= border <= mixed <= 2 and (not law or border == mixed), "mixed decisions"
    )
    require(
        1 <= len(path) <= 24 and ns > 0 and all(0 <= x <= 64 for x in path),
        "history work",
    )
    cost.update(
        histories=1, history_moves=len(path), history_ns=ns, short=int(len(path) < 24)
    )
    return History(int(border == 2), len(path), ns)


def assess(score, n):
    d = 4 * score + n
    if d * d <= 16 * 200 * n:
        return 0
    return 1 if d < 0 else -1


def audit(stream, law, seed, cost):
    counts = [0] * 9
    prior = moves = ns = 0
    for limit in LIMITS:
        tag, *raw = next(stream).split()
        kind, key, n, steps, elapsed, *hist = map(int, raw)
        require(tag == "D" and (kind, key, n) == (law, seed, limit), "audit order")
        require(
            len(hist) == 9 and min(hist) >= 0 and sum(hist) == n - prior, "audit pairs"
        )
        require(
            6 * (n - prior) <= steps <= 100 * (n - prior) and elapsed > 0, "audit moves"
        )
        counts = [a + b for a, b in zip(counts, hist, strict=True)]
        moves += steps
        ns += elapsed
        sample = Sample(n, moves, ns, tuple(counts), assess(total(counts), n))
        if not prior:
            first = sample
        prior = n
        if sample.severity:
            break
    name = LAWS[law]
    cost.update({name + "_pairs": n, name + "_steps": moves, name + "_ns": ns})
    return first, sample


def read(stream, job, cost):
    tag, *parts = next(stream).split()
    key, a, c, steps, ns = map(int, parts)
    require(
        tag == "N" and (key, a, c) == job[:3] and steps >= 36 and ns > 0,
        "pair identity",
    )
    cost.update(redraw_steps=steps, redraw_ns=ns)
    blocks = {}
    for law in range(2):
        for k in range(4):
            tag, *raw = next(stream).split()
            kind, j, seed, n, net, partial, elapsed = map(int, raw)
            require(
                tag == "B" and (kind, j, seed) == (law, k, job[3 + 4 * law + k]),
                "block order",
            )
            require(
                n > 0
                and abs(net) <= 2 * n
                and 0 <= partial < 100
                and 6 * n <= 1024 - partial <= 100 * n
                and elapsed > 0,
                "block accounting",
            )
            cost.update(
                blocks=1,
                block_steps=1024,
                partial=partial,
                block_pairs=n,
                block_ns=elapsed,
            )
            blocks[law, k] = Block(n, net, partial, elapsed)
    scores = tuple(audit(stream, law, job[11 + law], cost) for law in range(2))
    return blocks, scores


def assign(cues, flip):
    """Permute one bit even if the prior games stopped at different lengths."""
    require(flip in (0, 1) and len(cues) == 2 and set(cues) <= {0, 1}, "cue")
    return tuple(
        {"cue": cues[i], "shuffle": cues[i ^ flip], "swap": cues[1 - i]}
        for i in range(2)
    )


def decide(name, cue, tight, blocks):
    if name == "base":
        return Decision(True)
    if name == "tight":
        return Decision(tight)
    require(name in PAID, "method")
    paid = []
    use_edge = 0
    for k in range(4):
        if name == "adaptive" and k >= 2:
            a, b = paid[:2]
            law = int(b.net * a.n < a.net * b.n)
        elif name in ("split", "adaptive"):
            law = k % 2
        elif name in LAWS:
            law = LAWS.index(name)
        else:
            law = cue
        use_edge += law
        paid.append(blocks[law, k])
    n = sum(x.n for x in paid)
    keep = 10 * sum(x.net for x in paid) > -n
    return Decision(
        keep, n, sum(x.partial for x in paid), use_edge, sum(x.ns for x in paid)
    )


def vote(control, test, certain, possible):
    """Minimize the difference in pool harms under shared unresolved labels."""
    if control & certain and not test & possible:
        return 1
    if not control & certain and (test - control) & possible:
        return -1
    return 0
