"""Reconstruct simulator events, packed initialization, and greedy actions independently."""

import math
import struct

from design import mean, require
from replay import MASK, shuffle, words

F = struct.Struct(">f")
U = struct.Struct(">I")
D = struct.Struct(">d")
W = struct.Struct(">Q")


def f32(x):
    return F.unpack(F.pack(x))[0]


def fbits(x):
    return U.unpack(F.pack(x))[0]


def draw(seq):
    return min(1.0 - 2.0**-53, ((next(seq) >> 11) + 0.5) / 2**53)


def reset(seq):
    sign = 1 if draw(seq) < 0.5 else -1
    return sign * (0.4 + 0.8 * draw(seq)), 0.3 * (draw(seq) - 0.5)


def step(state, action):
    p, v = state
    u = 0.75 * v + 0.12 * (action - 1)
    q = p + u
    r = abs(p) - abs(q) - 0.04
    stopped = abs(q) <= 0.13 and abs(u) <= 0.12
    escaped = abs(q) > 1.6
    if stopped:
        r += 1.2
    if escaped:
        r -= 1.0
    return (q, u), r, stopped, escaped


def grid():
    for sign in (1, -1):
        for i in range(4):
            for j in range(4):
                yield sign * (0.095 + 0.003 * i / 3), -sign * (0.1695 + 0.001 * j / 3)


def view(state):
    return f32(state[0]), f32(state[1] / 0.4)


def protected(state):
    p, v = view(state)
    return (
        f32(0.09499) <= abs(p) <= f32(0.09801)
        and f32(f32(0.16949) / f32(0.4)) <= abs(v) <= f32(f32(0.17051) / f32(0.4))
        and p * v < 0
    )


def optimum(state, priced):
    p, v = map(abs, state)
    a = 0.75 * v
    if priced:
        return 1, 2 * p - a - 0.04 + 0.95 * (1.16 - 0.75 * a)
    return 2 if state[0] > 0 else 0, 1.04 + a


def initial(seed):
    rng = words(seed)

    def fill(n, m):
        return [f32((2 * draw(rng) - 1) * math.sqrt(6 / (n + m))) for _ in range(n * m)]

    layer, head = fill(2, 32), fill(32, 3)
    return layer + [0.0] * 32 + [x for a in range(3) for x in head[a::3]] + [0.0] * 3


def independent_tape(seed):
    seq = words(seed)
    live = []
    calls = checksum = 0
    while len(live) < 4096:
        current = reset(seq)
        for t in range(24):
            while True:
                z = 3 * next(seq)
                if (z & MASK) >= 1:
                    break
            action = z >> 64
            nxt, r, ok, escape = step(current, action)
            done = ok or escape or t == 23
            skip = protected(current) or protected(nxt)
            for x in view(current) + view(nxt):
                checksum = (65599 * checksum + fbits(x)) & MASK
            checksum = (65599 * checksum + W.unpack(D.pack(r))[0]) & MASK
            checksum = (65599 * checksum + action + 3 * skip + 6 * done) & MASK
            if not skip:
                live.append(not (ok or escape))
            calls += 1
            current = nxt
            if done or len(live) == 4096:
                break
    return calls, checksum, live


def inputs(fields, seeds):
    require(len(fields) == 17 and fields[0] == "tape", "missing tape")
    require([int(q) for q in fields[1:7]] == seeds[:6], "tape roles")
    _, late, seed, order, init, panel, _ = seeds
    calls, checksum, live = independent_tape(seed)
    positions = []
    source = words(order)
    while len(positions) < late * 64:
        ids = list(range(4096))
        shuffle(ids, source)
        positions.extend(ids)
    positions = positions[: late * 64]
    index = 0
    for i in positions:
        index = (65599 * index + i) & MASK
    total = sum(live[i] for i in positions)
    extra = sum(live[i] for i in positions[401 * 64 :])
    require(
        [int(x) for x in fields[7:12]] == [calls, checksum, index, total, extra],
        "replay inputs",
    )
    require(
        fields[-1] == "".join(f"{fbits(x):08x}" for x in initial(init)),
        "parameter identity",
    )
    clocks = list(map(int, fields[12:16]))
    require(min(clocks) > 0, "input clocks")
    starts = words(panel)
    return [reset(starts) for _ in range(128)] + list(grid()), [
        calls,
        total + extra,
        *clocks,
    ]


def unpack(bits):
    require(len(bits) == 195 * 8, "parameter count")
    model = struct.unpack(">195f", bytes.fromhex(bits))
    require(all(map(math.isfinite, model)), "non-finite readout")
    return model


def greedy(model, state):
    p, v = view(state)
    h = [
        max(0.0, f32(f32(f32(p * model[i]) + f32(v * model[32 + i])) + model[64 + i]))
        for i in range(32)
    ]
    values = []
    for a in range(3):
        off = 96 + a * 32
        s = [0.0] * 8
        for i, x in enumerate(h):
            s[i % 8] = f32(s[i % 8] + f32(x * model[off + i]))
        t = [f32(x + y) for x, y in zip(s[:4], s[4:], strict=True)]
        total = f32(f32(t[0] + t[1]) + f32(t[2] + t[3]))
        values.append(f32(total + model[192 + a]))
    return max(range(3), key=values.__getitem__)


def score(starts, prices, traces, bits, full):
    model = unpack(bits)
    scores = []
    checked = 0
    for i, (start, actions) in enumerate(zip(starts, traces.split(","), strict=True)):
        require(
            1 <= len(actions) <= 24 and all(a in "012" for a in actions),
            "episode shape",
        )
        state = start
        discounted = 0.0
        factor = 1.0
        check = full or i in (0, 127, 128, 144)
        for t, a in enumerate(map(int, actions), 1):
            if check:
                require(greedy(model, state) == a, "greedy action mismatch")
                checked += 1
            state, reward, stopped, escaped = step(state, a)
            if prices and a != 1:
                reward -= 0.2
            discounted += factor * reward
            factor *= 0.95
            require(
                (stopped or escaped or t == 24) == (t == len(actions)), "trajectory end"
            )
        row = {
            "return": discounted,
            "success": stopped,
            "escape": escaped,
            "timeout": not (stopped or escaped),
            "steps": len(actions),
            "thrust": len(actions) - actions.count("1"),
        }
        if i >= 128:
            act, bound = optimum(start, prices)
            require(discounted <= bound + 1e-10, "witness optimum exceeded")
            row.update(hit=int(actions[0]) == act, regret=bound - discounted)
        scores.append(row)

    def summary(rows):
        return {k: mean(r[k] for r in rows) for k in rows[0]}

    return summary(scores[:128]), summary(scores[128:]), checked
