"""Replay all first-child draws without using the search or its compiled rules."""

import math
import struct
from functools import lru_cache

from panel import decode, require

BOX = decode.boxes
JOBS = decode.schedule
WORD = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15


def replay_boxes(legal, player, score, moves):
    """A face scores on the move with the largest position among its remaining edges."""
    when = {a: i for i, a in enumerate(moves)}
    require(when.keys() == set(legal) and len(when) == len(moves), "box permutation")
    counts = [0] * len(legal)
    for face in BOX.FACES:
        last = max(when.get(a, -1) for a in face)
        if last >= 0:
            counts[last] += 1
    actor = player
    total = score
    for taken in counts:
        if taken and actor == player:
            total += taken
        if not taken:
            actor = 1 - actor
    return total


def child_boxes(seed, edge, rng):
    legal, player, scores = BOX._start(seed)
    permutation = list(range(24))
    rng.shuffle(permutation)
    moves = [edge] + [a for a in permutation if a in legal and a != edge]
    return replay_boxes(legal, player, scores[player], moves), 15


def penalty(job, finish):
    return job[1] * max(0, finish - job[2])


def child_jobs(seed, edge, rng):
    jobs = JOBS.world(seed)
    clock = jobs[edge][0]
    remaining = set(range(12)) - {edge}
    total = 0
    while remaining:
        ids = list(range(12))
        rng.shuffle(ids)
        pair = [i for i in ids if i in remaining][:2]
        a = min(pair, key=lambda i: jobs[i][2])
        remaining.remove(a)
        clock += jobs[a][0]
        total -= penalty(jobs[a], clock)
    return total, 11


@lru_cache(maxsize=8192)
def moves(own, other):
    options = {}
    empty = WORD ^ (own | other)
    while empty:
        bit = empty & -empty
        empty -= bit
        a = bit.bit_length() - 1
        taken = 0
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                if x == y == 0:
                    continue
                i, j = divmod(a, 8)
                line = 0
                while 0 <= (i := i + x) < 8 and 0 <= (j := j + y) < 8:
                    pos = 1 << (8 * i + j)
                    if pos & other:
                        line |= pos
                    else:
                        if pos & own:
                            taken |= line
                        break
        if taken:
            options[a] = (other ^ taken, own | bit | taken)
    return options


def child_game(position, edge, rng):
    own, other = moves(*position)[edge]
    steps = passes = 0
    while passes < 2:
        choices = moves(own, other)
        word = rng.next()
        if choices:
            action = tuple(choices)[word % len(choices)]
            own, other = choices[action]
            passes = 0
        else:
            own, other = other, own
            passes += 1
        steps += 1
    diff = (own.bit_count() - other.bit_count()) * (1 if steps % 2 else -1)
    return (diff > 0) - (diff < 0), steps


def traces(unit, description, labels):
    """The one-copy trace is a prefix of four. Each value is a sum, before division."""
    env = unit.seed
    if unit.task == "G":
        env = tuple(int(s, 16) for s in description.split("|")[3:5])
    fn = {"G": child_game, "D": child_boxes, "J": child_jobs}[unit.task]
    out = {(mode, v): {} for mode in "IS" for v in (0, 1)}
    for mode in "IS":
        for action in labels:
            score = steps = 0
            tag = 0 if mode == "S" else action + 1
            for copy in range(4):
                rng = BOX.Stream(unit.tape ^ copy ^ (4 * tag))
                total, n = fn(env, action, rng)
                score += total
                steps += n
                if copy in (0, 3):
                    out[mode, int(copy > 0)][action] = (score, steps)
    return out


def estimate(unit, traces, mode, v):
    q = {a: score / (4 if v else 1) for a, (score, _) in traces[mode, v].items()}
    if unit.task == "J":
        for a, job in enumerate(JOBS.world(unit.seed)):
            q[a] -= penalty(job, job[0])
    return q


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def opening(unit, copies):
    edges, player, score = BOX._start(unit.seed)
    key = ((BOX.key(unit.seed) * 16 + score[0]) * 16 + score[1]) * 512 + 216 + player
    BOX.Stream(WORD ^ unit.play ^ key).shuffle(edges)
    total = 0
    for i in range(copies):
        rest = edges.copy()
        BOX.Stream(unit.play ^ key ^ ((i * GOLD) & WORD)).shuffle(rest)
        total += replay_boxes(edges, player, score[player], rest)
    faces = [set(edges).intersection(f) for f in BOX.FACES]
    priority = {
        a: sum(s == {a} for s in faces) or -sum(a in s and len(s) == 2 for s in faces)
        for a in edges
    }
    return edges, priority, total / copies


def scale(q, root):
    # Standardized divides the RMS error by sqrt(2). Here every action has one visit.
    require(len(q) == 16, "first Dots phase")
    return 1 / max(
        1e-8, math.sqrt(sum((value - root) ** 2 for value in q.values()) / (2 * len(q)))
    )


def first_cut(edges, prior, informed, q, multiplier):
    weights = {
        a: f32(1 + x if x > 0 else 1 / (1 - x)) if informed else 1
        for a, x in prior.items()
    }
    mass = sum(weights.values())
    order = sorted(edges, key=weights.get, reverse=True)
    ranks = {a: math.log(f32(weights[a] / mass)) + multiplier * q[a] for a in edges}
    return sum(1 << a for a in sorted(order, key=ranks.get, reverse=True)[:8])
