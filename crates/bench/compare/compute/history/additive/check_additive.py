"""Verify each bank, its shuffled passes, and the deployed policies."""

from additive_design import ALL_STOPS, BANK, PERIODS, ROWS, STOPS, environment

# isort: split
from check_duel import floats, initial, metrics, verify_scores
from duel_design import draw, f32, require


def trace(req, out):
    rng, seed, mask = req["seeds"]
    width = int(req["task"][-1])
    support = [
        sorted(range(8), key=lambda a: draw(mask, 8 * r + a))[:width]
        for r in range(ROWS)
    ]
    require(
        support == out["support"] and len(out["trace"]) == BANK * ROWS,
        "support or bank",
    )
    for k, key in enumerate(out["trace"]):
        j = 3 * k
        action = support[k % ROWS][int(draw(rng, j) * 6) % width]
        actual = action + 8 * (draw(rng, j + 1) < 0.75) + 16 * (draw(rng, j + 2) < 0.5)
        require(key == actual, "payment or movement")
    order = list(range(BANK))
    for h in (3 * BANK * ROWS, 3 * BANK * ROWS + BANK):
        order.extend(sorted(range(BANK), key=lambda i: draw(rng, i + h)))
    require(order[:334] == out["replay"], "bank order")
    w = floats(out["initial"], 392)
    require(w == initial(seed), "initial model")
    return w


def dates(step):
    numbers = [step * i for i in range(4, 13)]
    target = [x // 12 for x in numbers]
    order = sorted(range(9), key=lambda i: -(numbers[i] % 12))
    for i in order[: 6 * step - sum(target)]:
        target[i] += 1
    return target


def average(samples, step):
    values = [0.0] * 392
    for k in dates(step):
        for j, w in enumerate(samples[k]):
            values[j] += w
    return tuple(f32(v / 9) for v in values)


def inspect(req, out, cost):
    task = req["task"]
    train = environment(task, True)
    test = environment(task, False)
    w = trace(req, out)
    states = train.states + test.states
    rows, peak, flips = verify_scores(w, states, out["scores"])
    first = out["arms"][0]
    for i, (key, y) in enumerate(
        zip(out["trace"][:ROWS], floats(first["first"], ROWS), strict=True)
    ):
        _, r, j = train.edges[i][key % 8][(key >> 3) & 1]
        reward = f32(r + (0.30 if key & 16 else -0.30))
        ref = reward if j is None else f32(reward + f32(f32(0.95) * max(rows[j])))
        require(abs(y - ref) < 1e-5, "first backup")
    require(
        req["order"]
        == [a["id"] for a in out["arms"]]
        == [a["id"] for a in cost["arms"]],
        "execution order",
    )
    require(cost["setup"] > 0, "setup")
    results = {}
    clocks = {}
    counts = len(states)
    for a, c in zip(out["arms"], cost["arms"], strict=True):
        idx = a["id"]
        stops = STOPS if idx == 0 else ALL_STOPS
        require(
            first["first"] == a["first"] and first["losses"][0] == a["losses"][0],
            "unequal start",
        )
        require(min(floats(a["losses"], stops[-1])) >= 0.0 and c["setup"] > 0, "loss")
        require(
            [k for k, _ in a["samples"]]
            == sorted({j for step in stops for j in dates(step)}),
            "captures",
        )
        samples = {k: floats(bits, 392) for k, bits in a["samples"]}
        prev = 0
        for step, window, t in zip(stops, a["windows"], c["windows"], strict=True):
            require(
                window["step"] == step and window["copies"] == step // PERIODS[idx],
                "clock",
            )
            require(
                t["fit"] > prev and all(t[k] > 0 for k in ("audit", "fold", "average")),
                "timer",
            )
            require(
                len(t["build"]) == len(t["inference"]) == 2
                and min(t["build"] + t["inference"]) > 0,
                "inference",
            )
            prev = t["fit"]
            clocks[idx, step] = (
                c["setup"],
                prev,
                t["fold"],
                t["average"],
                t["audit"],
                *t["build"],
                *t["inference"],
            )
            mean = average(samples, step)
            require(mean == floats(window["mean"], 392), "folded mean")
            for read, params, values in zip(
                "LU", (samples[step], mean), window["scores"], strict=True
            ):
                rows, error, n = verify_scores(params, test.states, values)
                counts += len(rows)
                peak = max(peak, error)
                flips += n
                results[idx, step, read] = metrics(test, rows, None)[:4]
    return results, clocks, (counts, peak, flips)
