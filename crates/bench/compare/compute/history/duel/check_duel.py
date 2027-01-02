"""Reconstruct the initial model and replay. Verify policies and deployment."""

import math
import statistics as st
import struct
import sys

from duel_design import COPIES, STOPS, SYSTEM, draw, environment, f32, require

sys.path.insert(1, str(SYSTEM))
from replay import words


def floats(values, n):
    require(len(values) == n, "float count")
    data = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *values))
    require(all(map(math.isfinite, data)), "non-finite value")
    return data


def initial(seed):
    rng = words(seed)

    def generate(n, width):
        scale = math.sqrt(6 / width)
        for _ in range(n):
            p = min(((next(rng) >> 11) + 0.5) * 2**-53, 1 - 2**-53)
            yield f32((2 * p - 1) * scale)

    return (*generate(96, 35), *[0.0] * 32, *generate(256, 40), *[0.0] * 8)


def verify_trace(req, out):
    rng, seed, mask = req["seeds"]
    support = [
        sorted(range(8), key=lambda a: draw(mask, 8 * r + a))[:3] for r in range(147)
    ]
    require(
        support == out["support"] and len(out["trace"]) == 147 * 288,
        "support or replay length",
    )
    for k, key in enumerate(out["trace"]):
        a = support[k % 147][int(draw(rng, 3 * k) * 3)]
        actual = (
            a + 8 * (draw(rng, 3 * k + 1) < 0.75) + 16 * (draw(rng, 3 * k + 2) < 0.5)
        )
        require(key == actual, "wrong action or outcome")
    w = floats(out["initial"], 392)
    require(w == initial(seed), "initial weights")
    return w


def predicted(w, states):
    columns = [w[128 + a : 384 : 8] for a in range(8)]
    for i, j, t in states:
        x, y = f32(i / 6), f32(j / 6)
        h = [
            max(0.0, x * w[k] + y * w[32 + k] + (t - 1) * w[64 + k] + w[96 + k])
            for k in range(32)
        ]
        yield tuple(
            w[384 + a] + sum(v * c for v, c in zip(h, col, strict=True))
            for a, col in enumerate(columns)
        )


def choice(row):
    return max(range(8), key=row.__getitem__)


def verify_scores(w, states, raw):
    scores = floats(raw, len(states) * 8)
    rows = [scores[i : i + 8] for i in range(0, len(scores), 8)]
    peak = 0.0
    flips = 0
    for row, ref in zip(rows, predicted(w, states), strict=True):
        for x, y in zip(row, ref, strict=True):
            e = abs(x - y)
            require(e <= 1e-4 * (1 + abs(x)), "deployed score")
            peak = max(peak, e)
        flips += choice(row) != choice(ref)
    return rows, peak, flips


def first_labels(model, out, rows):
    a = out["arms"][0]
    for i, (key, y) in enumerate(
        zip(out["trace"][:147], floats(a["first"], 147), strict=True)
    ):
        _, r, j = model.edges[i][key % 8][(key >> 3) & 1]
        reward = f32(r + (0.30 if key & 16 else -0.30))
        ref = reward if j is None else f32(reward + f32(f32(0.95) * max(rows[j])))
        require(abs(y - ref) < 1e-5, "first backup")


def dates(step):
    return [i * step // 12 for i in range(4, 13)]


def average(samples, step):
    rows = [samples[k] for k in dates(step)]
    mean = [0.0] * 392
    for row in rows:
        for i, x in enumerate(row):
            mean[i] += x
    return tuple(f32(v / 9) for v in mean)


def metrics(model, rows, support):
    policy = [choice(row) for row in rows]
    payoff = model.evaluate(policy)
    error = 0.0
    centered = 0.0
    for row, q in zip(rows, model.truth, strict=True):
        diffs = [x - y for x, y in zip(row, q, strict=True)]
        mu = math.fsum(diffs) / 8
        error += mu**2
        centered += math.fsum((x - mu) ** 2 for x in diffs) / 8
    n = len(rows)
    missing = (
        st.fmean(a not in seen for a, seen in zip(policy, support, strict=True))
        if support
        else None
    )
    return (
        payoff,
        (payoff - model.random) / model.gap,
        error / n,
        centered / n,
        missing,
    )


def inspect(req, out, cost):
    task = req["task"]
    models = [environment(task, k) for k in ("seen", "new")]
    states = models[0].states + models[1].states
    initial = verify_trace(req, out)
    rows, peak, flips = verify_scores(initial, states, out["scores"])
    first_labels(models[0], out, rows)
    require(
        req["order"]
        == [a["id"] for a in out["arms"]]
        == [c["id"] for c in cost["arms"]],
        "execution order",
    )
    require(cost["setup"] > 0, "setup")
    results = {}
    counts = len(states)
    for a, c in zip(out["arms"], cost["arms"], strict=True):
        idx = a["id"]
        require(
            a["first"] == out["arms"][0]["first"]
            and a["losses"][0] == out["arms"][0]["losses"][0],
            "unequal start",
        )
        require(min(floats(a["losses"], 288)) >= 0 and c["setup"] > 0, "loss or setup")
        require(
            [j for j, _ in a["samples"]] == sorted(set(dates(120) + dates(288))),
            "capture dates",
        )
        samples = {j: floats(w, 392) for j, w in a["samples"]}
        previous = 0
        for step, w, t in zip(STOPS, a["windows"], c["windows"], strict=True):
            require(
                w["step"] == step and w["copies"] == step // COPIES[idx % 4], "clock"
            )
            require(
                t["fit"] > previous
                and all(t[k] > 0 for k in ("audit", "fold", "average")),
                "fit cost",
            )
            previous = t["fit"]
            require(
                len(t["build"]) == len(t["inference"]) == 2
                and min(t["build"] + t["inference"]) > 0,
                "inference cost",
            )
            mean = average(samples, step)
            require(mean == floats(w["mean"], 392), "folded mean")
            for readout, params, scores in zip(
                ("L", "U"), (samples[step], mean), w["scores"], strict=True
            ):
                rows, err, n = verify_scores(params, states, scores)
                counts += len(states)
                peak = max(peak, err)
                flips += n
                results[idx, readout, step, "seen"] = metrics(
                    models[0], rows[:147], out["support"]
                )
                results[idx, readout, step, "new"] = metrics(
                    models[1], rows[147:], None
                )
    return results, (counts, peak, flips)
