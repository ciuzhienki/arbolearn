"""Validate paired training records and evaluate every fixed and adaptive alternative."""

import gzip
import hashlib
import struct
from collections import defaultdict
from statistics import fmean

import correction as c
import worker as w
from worker import MODES, m, p, require

CELL = struct.Struct("<4d")
SCORE = struct.Struct("<90f")
ORDINARY = {"G": c.FIXED, "G1": c.ONE, "P": c.TABLES}
INFORMED = {"KG": c.FIXED, "KP": c.TABLES}


def schedule(streams):
    jump, local = streams[3:]
    j = 169 + int(132 * m.draw(jump, 0))
    return {
        "S": (673,) * 5,
        "J": (j,) * 5,
        "L": tuple(169 + int(132 * m.draw(local, i)) for i in range(5)),
    }


def check_block(block, b, task, seed, times):
    for k, sums in enumerate(block):
        row, a = divmod(k, 3)
        rate, r = m.oracle.law(task, row, a)
        slope = m.rewards(task, row)
        low = r - rate * slope
        high = low + slope
        start = times[row // 6]
        count = sum(
            m.draw(seed, 90 * i + k) < (rate if i + 1 < start else 0.6 * rate + 0.2)
            for i in range(28 * b, 28 * (b + 1))
        )
        hits = count if row % 6 < 4 else 0
        exact = (
            (28 - count) * low + count * high,
            (28 - count) * low**2 + count * high**2,
            hits,
            hits * high,
        )
        require(
            all(abs(x - y) < 1e-11 for x, y in zip(sums, exact, strict=True)),
            "observation replay",
        )


def optimal(rows):
    actions = bytearray(30)
    values = [0.0] * 32
    for i in reversed(range(30)):
        j, laws = rows[i]
        q = [r + a * values[j] + b * values[j + 1] for r, a, b in laws]
        actions[i] = max(range(3), key=q.__getitem__)
        values[i] = max(q)
    return bytes(actions)


def costs(ticks, schedule, spent):
    times = iter(ticks)
    require(min(ticks) > 0, "missing clocks")
    for (s, v), ids in schedule.items():
        spent["sample" if v == 3 else "mask"] += next(times)
        spent["moments"] += next(times)
        for _ in ids:
            spent["fits"] += 1
            previous = 0
            for _ in m.BUDGETS:
                current = next(times)
                require(current > previous, "noncumulative clocks")
                spent["training"] += current - previous
                previous = current
                spent["read"] += next(times)
                for _ in range(7):
                    spent["average"] += next(times)
                    spent["read"] += next(times)
    require(next(times, None) is None, "extra clocks")


def networks(read, controls, task, mode, v, ids):
    actions = {}
    predictions = {}
    for memory in ids:
        for t in m.BUDGETS:
            policies = read(240)
            require(max(policies) < 3, "network action")
            for name in ("F", "A", "K"):
                model, j = p.choice(controls, (task, v, t), mode, name)
                if model == memory:
                    actions[t, name] = policies[30 * j : 30 * j + 30]
        if memory == 9:
            require(all(0 < x < 1 for x in struct.unpack("<4d", read(32))), "posterior")
        for t in m.BUDGETS:
            model, _ = p.choice(controls, (task, v, t), mode, "F")
            if model == memory:
                scores = SCORE.unpack(read(SCORE.size))
                require(c.cache(scores)[0] == actions[t, "F"], "fixed score cache")
                predictions[t] = scores
    return actions, predictions


def decode(path, panel, root):
    payload = hashlib.sha256()
    returns = defaultdict(list)
    measures = defaultdict(list)
    spent = defaultdict(int)
    controls = w.fixed()
    with gzip.open(path, "rb") as f:

        def read(n):
            raw = f.read(n)
            require(len(raw) == n, "truncated panel")
            payload.update(raw)
            return raw

        for task, _, streams, orders, packet in w.jobs(panel, root, controls):
            require(read(w.HEAD.size) == packet, "request")
            changes = schedule(streams)
            require(
                struct.unpack("<6H", read(12)) == (changes["J"][0], *changes["L"]),
                "change times",
            )
            missing = bytes(x[2] for x in m.orders(streams[2]))
            require(read(30) == missing, "mask")
            full = None
            for (mode, v), ids in orders.items():
                observed = [v == 3 or missing[j // 3] != j % 3 for j in range(90)]
                require(
                    all(sum(observed[j::18]) >= 3 for j in range(18)),
                    "insufficient coordinate support",
                )
                blocks = [
                    list(CELL.iter_unpack(read(90 * CELL.size))) for _ in range(24)
                ]
                if v == 3:
                    for b, block in enumerate(blocks):
                        check_block(block, b, task, streams[0], changes[mode])
                    full = blocks
                else:
                    require(
                        all(
                            row == (full[i][k] if observed[k] else (0.0,) * 4)
                            for i, block in enumerate(blocks)
                            for k, row in enumerate(block)
                        ),
                        "masked moments",
                    )
                actions, predictions = networks(read, controls, task, mode, v, ids)
                rows = m.model(task, "stable" if mode == "S" else "jump")
                for t in m.BUDGETS:
                    key = task, v, t, mode
                    policies, diagnostics, elapsed = c.evaluate(
                        blocks[: t // 28], predictions[t], observed
                    )
                    spent["correction"] += elapsed
                    require(policies["F"] == actions[t, "F"], "reference")
                    for name in ("A", "K"):
                        policies[name] = actions[t, name]
                    policies["optimal"] = optimal(rows)
                    values = {name: m.value(pi, rows) for name, pi in policies.items()}
                    require(
                        max(values.values()) <= values["optimal"] + p.EPS,
                        "return upper bound",
                    )
                    returns[key].append(values)
                    measures[key].append(diagnostics)
            layout = w.clock(packet)
            clock_bytes = f.read(layout.size)
            require(len(clock_bytes) == layout.size, "truncated timing block")
            costs(layout.unpack(clock_bytes), orders, spent)
        require(not f.read(1), "extra records")
    return returns, measures, dict(spent), payload.hexdigest()


def tune(records):
    selected = {}
    table = [("task", "visible", "updates", "mode", "control", "choice", "mean")]
    for key in m.KEYS:
        for mode in ("both", *MODES):
            modes = MODES[:2] if mode == "both" else [mode]
            options = ORDINARY if mode == "both" else INFORMED
            data = [r for s in modes for r in records[*key, s]]
            require(len(data) == w.PANELS["tune"] * len(modes), "selection split")
            for control, ids in options.items():
                means = {k: fmean(row[k] for row in data) for k in ids}
                best = max(means.values())
                name = next(k for k in ids if best - means[k] <= p.EPS)
                selected[*key, mode, control] = name
                table.append((*key, mode, control, name, means[name]))
    return selected, p.text(table)
