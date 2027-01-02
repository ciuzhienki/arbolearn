"""Recover each shared replay, inspect clocks, and reconstruct complete witnesses."""

import math

from design_triangle import d, require
from evidence import average, decode, f32, floats, forecast, next_picks, scalar
from masked import complete, orders, table_actions


def dates(end):
    pairs = [divmod(end * j, 12) for j in range(4, 13)]
    increments = 6 * end - sum(t for t, _ in pairs)
    remainders = sorted(range(9), key=lambda j: -pairs[j][1])
    return [t + int(j in remainders[:increments]) for j, (t, _) in enumerate(pairs)]


def stream(path, mode):
    """Independently round every operation, including the quotient."""
    rows = path[::14] if mode == "Copy" else path
    narrow = float if mode == "precision" else f32
    result = list(rows[0])
    for step, weights in enumerate(rows[1:], 1):
        ratio = narrow(1 / (step + 1) if mode == "Mean" else 2 / (step + 2))
        for i, x in enumerate(weights):
            result[i] = narrow(result[i] + narrow(ratio * narrow(x - result[i])))
    if mode == "precision":
        mass = len(rows) * (len(rows) + 1) // 2
        for m, column in zip(result, zip(*rows, strict=True), strict=True):
            direct = math.fsum(i * x for i, x in enumerate(column, 1)) / mass
            require(abs(m - direct) <= 1e-12 * max(1, abs(m)), "triangular weights")
    return tuple(map(f32, result))


def expected(path, end, xs):
    samples = [path[t] for t in dates(end)]
    for index in range(16):
        yield tuple(forecast(average(samples, index), xs))
    for name in ("Triangle", "Copy", "Mean", "precision"):
        yield tuple(forecast(stream(path[: end + 1], name), xs))


def playback(task, xs, request, data, model):
    seed, _, _, mask = request["seeds"]
    visible = [row[0] for row in orders(mask)]
    require(
        visible == data["visible"]
        and len(data["outcomes"]) == request["ends"][1]
        and len(data["plans"]) == len(model["windows"]) == 2,
        "dimensions or mask",
    )
    keys = [3 * i + a for i, a in enumerate(visible)]
    laws = d.e.laws(task, xs)
    counts = [[0.0, 0, 0] for _ in range(90)]
    outside = 0
    previous = 0
    for t, (outcome, code) in enumerate(
        zip(data["outcomes"], model["picks"], strict=True), 1
    ):
        require(type(outcome) is int and 0 <= outcome < 2**30, "packed outcomes")
        backups = decode(code)
        for i, k in enumerate(keys):
            y = (outcome >> i) & 1
            p, offset, bonus = laws[k]
            require(y == (d.e.data.draw(seed, 90 * (t - 1) + k) < p), "sample outcome")
            if task == "throughput":
                a = k % 3
                income = 0.16 * a - 0.06 * (a == 2) + 0.20 * (i % 2)
                reward = income - (1 - y) * bonus
            else:
                reward = offset + y
            row = counts[k]
            row[0] += reward
            row[2] += 1
            if i % 6 < 4:
                row[1] += y
                outside += next(backups) != visible[i - i % 2 + 2 + y]
        if t in request["ends"]:
            h = request["ends"].index(t)
            fit = model["windows"][h]
            require(
                fit["end"] == t
                and fit["copies"] == t // 14
                and fit["outside"] == outside,
                "wrong clock or backup",
            )
            current = scalar(fit["huber"])
            require(current >= previous, "noncumulative loss")
            previous = current
            local, _, pool = complete(xs, counts)
            plans = table_actions(xs, local, pool, False, request["witness"])[0]
            require(list(map(list, plans)) == data["plans"][h], "planner actions")


def inspect(task, request, data, model):
    xs = d.e.Job(task, 0, False, request["seeds"]).support
    playback(task, xs, request, data, model)
    path = [floats(row, 227) for row in model["trace"]]
    require(
        len(path) == (request["ends"][1] + 1 if request["witness"] else 0),
        "witness length",
    )
    if path:
        next_picks(model, dict(enumerate(path)), xs, data["outcomes"])
    for fit in model["windows"]:
        require(len(fit["sample"]) == 16 and len(fit["online"]) == 3, "forecast menu")
        scores = [
            floats(row, 90)
            for row in (*fit["sample"], *fit["online"], fit["precision"])
        ]
        if path:
            require(
                all(
                    a == b
                    for a, b in zip(scores, expected(path, fit["end"], xs), strict=True)
                ),
                "witness forecast",
            )
        yield xs, fit, scores
