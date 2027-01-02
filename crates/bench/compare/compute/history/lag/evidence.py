"""Reconstruct tapes, fitted tables, backup actions, target witnesses, and forecasts."""

import math
import struct

from design_lag import BUDGETS, CLOCKS, e, require
from masked import complete, orders, table_actions


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def floats(bits, n):
    require(len(bits) == n, "width")
    values = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *bits))
    require(all(map(math.isfinite, values)), "nonfinite output")
    return values


def scalar(bits):
    x = struct.unpack("<d", struct.pack("<Q", bits))[0]
    require(math.isfinite(x) and x >= 0.0, "loss")
    return x


def decode(code):
    require(type(code) is int and 0 <= code < 3**20, "packed actions")
    for _ in range(20):
        code, a = divmod(code, 3)
        yield a


def replay(task, xs, request, data):
    seed, _, _, mask = request["seeds"]
    visible = [row[0] for row in orders(mask)]
    require(
        data["visible"] == visible
        and len(data["outcomes"]) == 672
        and len(data["plans"]) == 2,
        "replay dimensions or mask",
    )
    laws = e.laws(task, xs)
    indices = [3 * i + a for i, a in enumerate(visible)]
    raw = [[0.0, 0, 0] for _ in range(90)]
    arms = []
    rewards = []
    for i, a in enumerate(visible):
        if task == "throughput":
            income = 0.16 * a - 0.06 * (a == 2) + 0.20 * (i % 2)
            rewards.append((income - (0.25 + 0.25 * (i // 2 % 3)), income))
        else:
            rewards.append((-0.18 * a, 1 - 0.18 * a))
    for step, bits in enumerate(data["outcomes"]):
        require(type(bits) is int and 0 <= bits < 2**30, "packed outcomes")
        actual = []
        for i, k in enumerate(indices):
            y = (bits >> i) & 1
            require(
                y == (e.data.draw(seed, 90 * step + k) < laws[k][0]), "sample outcome"
            )
            raw[k][0] += rewards[i][y]
            raw[k][2] += 1
            if i % 6 < 4:
                actual.append(visible[i - i % 2 + 2 + y])
                raw[k][1] += y
        arms.append(actual)
        if step + 1 in BUDGETS:
            local, _, pool = complete(xs, raw)
            policies = table_actions(
                xs, local, pool, request["blind"], request["witness"]
            )[request["blind"]]
            require(
                data["plans"][BUDGETS.index(step + 1)] == list(map(list, policies)),
                "planner policy",
            )
    return arms


def dates(n):
    return tuple(range(n // 3, n + 1, n // 12))


def average(path, rule):
    if rule >= 7:
        return path[rule - 7]
    tail = (9, 9, 9, 2, 3, 5, 7)[rule]
    active = path[-tail:]
    values = list(active[0])
    for k, row in enumerate(active[1:], 2):
        ratio = {1: 0.25, 2: 0.5}.get(rule, 1 / k)
        for i, w in enumerate(row):
            values[i] += ratio * (w - values[i])
    return tuple(map(f32, values))


def forecast(w, xs):
    """Independent scalar f32 implementation including the eight-lane head reduction."""
    for x in xs:
        first = [f32((2 * x - 1) * u) for u in w[:32]]
        for t in (-1, 0, 1):
            second = [f32(u + t * v) for u, v in zip(first, w[32:64], strict=True)]
            for condition in (-1, 1):
                hidden = [
                    max(0.0, f32(f32(u + condition * v) + b))
                    for u, v, b in zip(second, w[64:96], w[96:128], strict=True)
                ]
                for a in range(3):
                    lanes = [0.0] * 8
                    for i, h in enumerate(hidden):
                        lanes[i % 8] = f32(lanes[i % 8] + f32(h * w[128 + 3 * i + a]))
                    p, q, r, s = [f32(lanes[i] + lanes[i + 4]) for i in range(4)]
                    yield f32(w[224 + a] + f32(f32(p + q) + f32(r + s)))


def feedback(col):
    total = col[0]
    for entry in col[1:]:
        total += entry
    return f32(total / len(col))


def next_picks(arm, path, xs, outcomes):
    """Each stored online model chooses the next update's live actions."""
    for t, weights in path.items():
        if t == len(outcomes):
            continue
        policy = e.panel.policy(tuple(forecast(weights, xs)))
        choices = [
            policy[i - i % 2 + 2 + ((outcomes[t] >> i) & 1)]
            for i in range(30)
            if i % 6 < 4
        ]
        require(choices == list(decode(arm["picks"][t])), "wrong online backup choices")


def inspect_trace(arm, index):
    rows = arm["trace"]
    require(
        [r[0] for r in rows] == sorted({14, 21, 28, 35, 42, *dates(336), *dates(672)}),
        "witness dates",
    )
    online = {t: floats(x, 227) for t, x, _ in rows}
    targets = {t: floats(y, 227) for t, _, y in rows}
    clock = CLOCKS[index]
    for t, target in targets.items():
        if clock in ("H7", "H14", "H28", "F"):
            period = (7, 14, 28, 14)[index]
            if clock == "F" and t < 28 or t < period:
                require(target == targets[14], "initial target changed")
            else:
                require(target == online[t - t % period], "hard copy")
        elif t in (28, 42):
            inputs = {"M": [t - 7], "S": [t - 14, t - 7, t], "E": [t - 14, t]}[clock]
            cols = zip(*(online[i] for i in inputs), strict=True)
            require(
                tuple(feedback(col) for col in cols) == target,
                "target arithmetic",
            )
        elif t in (21, 35):
            require(target == targets[t - 7], "early change")
    return online, targets


def witnesses(arms):
    state = [inspect_trace(arm, j) for j, arm in enumerate(arms)]
    for t in (14, 21, 28):
        require(all(a[t] == state[2][0][t] for a, _ in state[3:]), "warmup")
    require(
        all(frozen[14] == state[2][1][14] for _, frozen in state[3:]), "initial target"
    )
    w = state[2][0]
    for i, (a, b, c) in enumerate(zip(w[14], w[21], w[28], strict=True)):
        d = a - 2 * b + c
        for arm, denom in ((5, 3), (6, 2)):
            require(
                abs(state[arm][1][28][i] - (b + d / denom))
                <= 1e-7 * max(1, abs(a), abs(b), abs(c)),
                "curvature",
            )
    return [online for online, _ in state]


def verify_picks(arm, index, expected):
    n = 0
    for t, (code, actions) in enumerate(zip(arm["picks"], expected, strict=True), 1):
        n += sum(a != v for a, v in zip(decode(code), actions, strict=True))
        if t in BUDGETS:
            row = arm["windows"][BUDGETS.index(t)]
            require(row["end"] == t and row["outside"] == n, "backup count")
            copies = t // (7, 14, 28, 14, 14, 14, 14)[index] - (index > 2)
            require(row["copies"] == copies, "copies")


def losses(arm):
    previous = 0.0
    for row in arm["windows"]:
        loss, tail = map(scalar, (row["huber"], row["tail"]))
        last = floats([row["last"]], 1)[0]
        require(0 <= last <= tail <= loss - previous + 1e-9, "loss windows")
        previous = loss
        yield (
            loss / row["end"],
            tail / 112,
            last,
            row["outside"] / (20 * row["end"]),
            row["copies"],
        )


def inspect(task, request, data, arms):
    require(len(arms) == 7 and all(len(a["windows"]) == 2 for a in arms), "missing fit")
    xs = e.Job(task, 0, request["blind"], request["seeds"]).support
    expected = replay(task, xs, request, data)
    for j, arm in enumerate(arms):
        verify_picks(arm, j, expected)
        if j >= 3:
            t = 42 if j == 3 else 28
            require(arm["picks"][:t] == arms[2]["picks"][:t], "shared backup history")
    state = None
    if request["witness"]:
        state = witnesses(arms)
        for arm, path in zip(arms, state, strict=True):
            next_picks(arm, path, xs, data["outcomes"])
    else:
        require(all(a["trace"] == [] for a in arms), "unexpected witness")
    query = e.MIDPOINTS if request["blind"] else xs
    for b, end in enumerate(BUDGETS):
        streams = [iter(a["windows"][b]["predictions"]) for a in arms]
        seen = {}
        rows = []
        for arm, rule in request["recipe"][b]:
            q = floats(next(streams[arm]), len(query) * 18)
            require(seen.setdefault((arm, rule), q) == q, "repeated forecasts")
            if state:
                w = average([state[arm][t] for t in dates(end)], rule)
                require(q == tuple(forecast(w, query)), "independent neural forecast")
            rows.append((e.panel.policy(q), q))
        require(
            all(next(stream, None) is None for stream in streams), "extra forecasts"
        )
        rows.extend((bytes(policy), None) for policy in data["plans"][b])
        yield end, query, rows
