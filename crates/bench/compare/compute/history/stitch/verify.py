"""Independent checks for every draw and matching count, and selected target and model reads."""

import math
from collections import Counter

from design import (
    DISCOUNT,
    HORIZON,
    STOPS,
    draw,
    f32,
    floats,
    greedy,
    offers,
    positions,
    require,
)

DATES = (1, 2, 7, 8, 14, 15, 28, 29, 48, 49, 96)


def replay(row):
    args = row["args"]
    outcomes, phase = row["tape"]
    law = list(offers(args[4], positions(args)[:5]))
    n = len(law) // 3
    require(phase == [int(3 * draw(int(args[3]), i)) for i in range(n)], "phase")
    require(len(outcomes) == 96 * n * 3, "sample count")
    seed = int(args[0])
    for i, y in enumerate(outcomes):
        p = law[i // 3 % (n * 3)][0]
        require(y == ("1" if draw(seed, i) < p else "0"), "random draw")
    return law


def schedules(row, law, sparse):
    n = len(law) // 3
    horizon = HORIZON[row["args"][4]]
    outcomes, phase = row["tape"]
    frames = []
    used = bytearray(len(outcomes))
    for t in range(96):
        data = []
        edges = Counter()
        for state in range(n):
            group = []
            for slot in range(3):
                action = (t + phase[state]) % 3 if sparse else slot
                k = 3 * state + action
                index = t // 3 * 9 * n + 3 * k + (slot if sparse else t % 3)
                used[index] += 1
                y = int(outcomes[index])
                _, base, bonus = law[k]
                child = 2 * (state // 2 + 1) + y if (state // 2 + 1) % horizon else None
                if child is not None:
                    require(
                        child > state
                        and state // (2 * horizon) == child // (2 * horizon),
                        "edge identity",
                    )
                    edges[child] += 1
                group.append((action, f32(base + bonus * y), child))
            data.append(group)
        frames.append((data, sorted(edges), edges))
    require(used.count(1) == len(used), "observation reuse")
    return frames


def read_dates(stop):
    return range(stop // 3, stop + 1, stop // 12)


def readouts(trace, preds, task, xs):
    require(
        [k for k, _ in trace] == sorted(set().union(*map(read_dates, STOPS))),
        "read dates",
    )
    weights = {t: floats(bits, 227) for t, bits in trace}

    def forecast(w):
        for x in xs:
            for k in range(HORIZON[task]):
                t = f32(2 * k / (HORIZON[task] - 1) - 1)
                for c in (-1, 1):
                    h = [
                        max(
                            0.0,
                            (2 * x - 1) * w[i]
                            + t * w[32 + i]
                            + c * w[64 + i]
                            + w[96 + i],
                        )
                        for i in range(32)
                    ]
                    for a in range(3):
                        yield w[224 + a] + math.fsum(
                            y * w[128 + 3 * i + a] for i, y in enumerate(h)
                        )

    worst = 0.0
    for t, (last, uniform) in zip(STOPS, preds, strict=True):
        acc = [0.0] * 227
        for k in read_dates(t):
            acc = [a + b for a, b in zip(acc, weights[k], strict=True)]
        for w, scores in ((weights[t], last), ([f32(x / 9) for x in acc], uniform)):
            worst = max(
                worst, max(abs(x - y) for x, y in zip(forecast(w), scores, strict=True))
            )
    require(worst < 1e-4, "forecast disagreement")
    return worst


def fallback(kind, data, live, pi):
    # Missing actions are identified before any label contributes to an estimate.
    absent = [s for s in live if all(a != pi[s] for a, _, _ in data[s])]
    if kind == "D":
        return absent, live
    if kind == "J":
        return absent, absent
    need = set(absent)
    for s in live:
        for a, _, child in data[s]:
            if a == pi[s] and child is not None:
                need.add(child)
    return absent, sorted(need)


def labels(kind, data, gamma, pi, boundary):
    def expand(r, child, depth):
        if child is None:
            return r
        successors = [(v, ch) for a, v, ch in data[child] if a == pi[child]]
        if depth and successors:
            value = f32(
                math.fsum(expand(v, ch, depth - 1) for v, ch in successors)
                / len(successors)
            )
        else:
            value = boundary[child]
        return f32(r + f32(gamma * value))

    cap = {"D": 0, "T": 1, "J": len(data)}[kind]
    return [expand(r, ch, cap) for g in data for _, r, ch in g]


def witness(record, kind, data, live, need, pi, gamma, immediate):
    _, (raw, target, words), projected = record
    online = floats(raw, 3 * len(live))
    require(greedy(online) == tuple(pi[i] for i in live), "greedy selection")
    frozen = floats(target, 0 if immediate else 3 * len(need))
    items, scores = (live, online) if immediate else (need, frozen)
    boundary = {s: scores[3 * j + pi[s]] for j, s in enumerate(items)}
    y = floats(words, 3 * len(data))
    require(
        tuple(labels(kind, data, gamma, pi, boundary)) == y, "target reconstruction"
    )
    values = floats(projected, len(y))
    clipped = sum(
        abs(f32(values[3 * i + a] - y[3 * i + j])) > 1
        for i, g in enumerate(data)
        for j, (a, _, _) in enumerate(g)
    )
    return clipped, len(y)


def timer(ns, n):
    require(len(ns) == n and all(type(y) is int and y >= 0 for y in ns), "timings")


def audit_fit(record, args, frames, clocks):
    key, choices, windows, trace, proof = record
    period = int(key[1 : key.index("-")])
    kind = key[0]
    check = args[6] == "1"
    require(
        bool(trace) == check and tuple(r[0] for r in proof) == (DATES if check else ()),
        "witness dates",
    )
    data_by_step = {r[0]: r for r in proof}
    n = len(frames[0][0])
    require(len(choices) == 96 * n, "action count")
    gamma = f32(DISCOUNT[args[4]])
    xs = positions(args)
    counters = [0] * 4
    missing = 0
    total = 0
    predictions = []
    traffic = []
    clip = volume = 0
    for t, (data, live, edges) in enumerate(frames, 1):
        pi = list(map(int, choices[(t - 1) * n : t * n]))
        require(
            [s for s, a in enumerate(pi) if a != 3] == live and max(pi) <= 3,
            "policy support",
        )
        absent, need = fallback(kind, data, live, pi)
        total += 3 * (n - 10)
        missing += sum(edges[s] for s in absent)
        counters[0] += 1
        counters[1] += len(live)
        counters[2] += int(bool(need) and period != 1)
        counters[3] += len(need) if period != 1 else 0
        if t in data_by_step:
            hit, count = witness(
                data_by_step[t], kind, data, live, need, pi, gamma, period == 1
            )
            clip += hit
            volume += count
        if t in STOPS:
            left, right, reported, copies, loss = windows[STOPS.index(t)]
            require(
                counters == reported and copies == t // period,
                "online and target usage",
            )
            require(floats([loss], 1)[0] >= 0, "loss")
            predictions.append(
                [floats(y, 6 * len(xs) * HORIZON[args[4]]) for y in (left, right)]
            )
            traffic.append((*counters, copies, total - missing, total))
    require(len(windows) == len(clocks) == 2, "stops")
    for a in clocks:
        timer(a, 9)
    require(all(a <= b for a, b in zip(*clocks, strict=True)), "cumulative times")
    require(counters[2] or clocks[-1][3] == 0, "target clock")
    error = readouts(trace, predictions, args[4], xs) if check else 0.0
    return predictions, traffic, error, clip, volume


def audit(row, args):
    require(
        row["args"] == args and set(row) == {"args", "tape", "results", "ns"}, "request"
    )
    law = replay(row)
    sample, times = row["ns"]
    timer([sample], 1)
    require(len(times) == len(row["results"]) == 2, "arrangements")
    panels = {}
    for j, ((sparse, models), (build, clocks)) in enumerate(
        zip(row["results"], times, strict=True)
    ):
        require(sparse == bool((int(args[6]) - 1 + j) % 2), "cost order")
        timer([build], 1)
        require([x[0] for x in models] == args[7 + int(sparse)].split(","), "fit order")
        frames = schedules(row, law, sparse)
        panels["sparse" if sparse else "dense"] = {
            r[0]: (*audit_fit(r, args, frames, c), c, build)
            for r, c in zip(models, clocks, strict=True)
        }
    return panels
