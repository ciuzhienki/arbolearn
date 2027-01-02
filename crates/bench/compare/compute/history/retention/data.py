"""Validate request, mask, switches, policies, posterior samples, and measured work."""

import gzip
import hashlib
import json
import math
import struct
from collections import defaultdict
from statistics import fmean

from program import FORECASTS, choice, digest, jobs, m, require


def direct(task, replay, mask, times, mark, v):
    """Use direct products and a single count per binary event as a numerical cross-check."""
    visible = m.orders(mask)
    slots = [3 * i + a for i in range(30) if i % 6 < 4 for a in visible[i][:v]]
    probabilities = [m.oracle.law(task, k // 3, k % 3)[0] for k in slots]
    hits = [[0.0] * len(slots) for _ in range(8)]
    decays = [0.5 ** (1 / (4 << i)) for i in range(7)] + [1.0]
    mass = [0.0] * 8
    weights = [0.125] * 8
    result = []
    for t in range(1, 673):
        outcomes = []
        for k, p in zip(slots, probabilities, strict=True):
            if t >= times[k // 18]:
                p = 0.6 * p + 0.2
            outcomes.append(m.draw(replay, (t - 1) * 90 + k) < p)
        for i, (decay, row) in enumerate(zip(decays, hits, strict=True)):
            n = mass[i]
            for j, hit in enumerate(outcomes):
                x = row[j] if hit else n - row[j]
                weights[i] *= (x + 0.5) / (1 + n)
                row[j] = row[j] * decay + hit
            mass[i] = n * decay + 1
        total = math.fsum(weights)
        require(total > 0 and min(weights) > 0, "direct product underflow")
        weights = [(t * w / total + 0.125) / (t + 1) for w in weights]
        if t in (mark - 1, mark + 27, 336, 672):
            result.append(sum(weights[:4]))
    return result


def schedules(jump, local):
    j = 169 + int(132 * m.draw(jump, 0))
    changes = tuple(169 + int(132 * m.draw(local, k)) for k in range(5))
    return {"S": ((673,) * 5, j), "J": ((j,) * 5, j), "L": (changes, min(changes))}


def decode(folder, panel, root, selected):
    path = folder / (panel + ".gz")
    meta = json.loads(path.with_suffix(".json").read_text())
    require(
        meta["body"] == digest(path)
        and 1 <= meta["workers"] <= 4
        and meta["elapsed_s"] > 0,
        "panel integrity",
    )
    requests = hashlib.sha256()
    payload = hashlib.sha256()
    actions = hashlib.sha256()
    scores = defaultdict(list)
    clocks = defaultdict(list)
    evidence = defaultdict(list)
    count = 0
    with gzip.open(path, "rb") as f:

        def read(n):
            b = f.read(n)
            require(len(b) == n, "incomplete panel")
            payload.update(b)
            return b

        for task, index, streams, schedule, packet in jobs(panel, root, selected):
            count += 1
            replay, _, mask, jump, local = streams
            requests.update(packet)
            require(read(len(packet)) == packet, "replay header")
            changes = schedules(jump, local)
            require(
                struct.unpack("<6H", read(12)) == (changes["J"][1], *changes["L"][0]),
                "switch",
            )
            require(read(30) == bytes(a[2] for a in m.orders(mask)), "mask")
            before = {}
            for (mode, v), ids in schedule.items():
                times, mark = changes[mode]
                rows = m.model(task, "stable" if mode == "S" else "jump")
                for i in ids:
                    for t in m.BUDGETS:
                        key = task, v, t
                        block = read(240)
                        actions.update(block)
                        require(max(block) < 3, "illegal action")
                        keep = (
                            range(8)
                            if not selected
                            else {
                                a
                                for name in (*FORECASTS, "U")
                                for j, a in [choice(selected, key, mode, name)]
                                if j == i
                            }
                        )
                        for a in keep:
                            scores[*key, mode, i, a].append(
                                m.value(block[30 * a : 30 * a + 30], rows)
                            )
                    if i == 9:
                        trace = struct.unpack("<4d", read(32))
                        require(all(0 < x < 1 for x in trace), "posterior")
                        if index == 0:
                            actual = direct(task, replay, mask, times, mark, v)
                            require(
                                all(
                                    abs(x - y) < 1e-9
                                    for x, y in zip(trace, actual, strict=True)
                                ),
                                "posterior replay",
                            )
                        if mode == "S":
                            before[v] = trace[0]
                        elif mode == "J":
                            require(trace[0] == before[v], "pre-change evidence")
                        fractions = tuple(
                            fmean(max(0, t - j + 1) / t for j in times)
                            for t in m.BUDGETS
                        )
                        evidence[task, v, mode].append(
                            (
                                max(times) - min(times),
                                sum(j <= mark + 27 for j in times),
                                *fractions,
                                *trace,
                            )
                        )
            layout = struct.Struct(f"<{6 + 32 * sum(packet[45:])}Q")
            # The full archive digest covers clocks. The payload digest covers reproducible values.
            timing = f.read(layout.size)
            require(len(timing) == layout.size, "truncated clocks")
            ticks = layout.unpack(timing)
            require(min(ticks) > 0, "clock resolution")
            ns = iter(ticks)
            for (mode, v), ids in schedule.items():
                clocks[task, v, mode].append(next(ns))
                for i in ids:
                    previous = 0
                    for t in m.BUDGETS:
                        row = tuple(next(ns) for _ in range(16))
                        require(row[0] > previous, "noncumulative training time")
                        clocks[task, v, mode, i, t].append(row)
                        previous = row[0]
            require(next(ns, None) is None, "trailing clock")
        require(not f.read(1), "trailing bytes")
    require(
        count == meta["jobs"]
        and meta["request"] == requests.hexdigest()
        and meta["payload"] == payload.hexdigest(),
        "payload integrity",
    )
    return scores, clocks, evidence, actions.hexdigest()
