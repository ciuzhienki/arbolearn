"""Reconstruct data, initial weights, age counts and all deployed forecasts."""

import math
import sys

from normalize_design import ARMS, HISTORY, PERIODS, d, require

# isort: split
from evidence import average, f32, floats
from inspect_triangle import dates
from masked import orders

sys.path.insert(1, str(HISTORY.parent / "system"))
from replay import words


def initial(seed):
    stream = words(seed)

    def weight():
        u = min(((next(stream) >> 11) + 0.5) * 2**-53, 1 - 2**-53)
        return f32((2 * u - 1) * math.sqrt(6 / 35))

    return tuple(
        [weight() for _ in range(96)]
        + [0.0] * 32
        + [weight() for _ in range(96)]
        + [0.0] * 3
    )


def replay(task, req, sample):
    seed, init, _, mask = req["seeds"]
    xs = d.e.Job(task, 0, False, req["seeds"]).support
    visible = [a[0] for a in orders(mask)]
    require(initial(init) == floats(sample["initial"], 227), "initial weights")
    require(sample["visible"] == visible, "incorrect mask")
    laws = d.e.laws(task, xs)
    require(len(sample["outcomes"]) == req["ends"][1], "short replay")
    indices = [3 * i + a for i, a in enumerate(visible)]
    for t, bits in enumerate(sample["outcomes"]):
        require(type(bits) is int and 0 <= bits < 2**30, "bad packed outcomes")
        for i, k in enumerate(indices):
            require(
                (bits >> i) & 1 == (d.e.data.draw(seed, t * 90 + k) < laws[k][0]),
                "sample changed",
            )
    return xs


def predict(w, xs):
    for x in xs:
        for t in (-1, 0, 1):
            for s in (-1, 1):
                h = [
                    (2 * x - 1) * w[k] + t * w[32 + k] + s * w[64 + k] + w[96 + k]
                    for k in range(32)
                ]
                if len(w) == 291:
                    mu = math.fsum(h) / 32
                    scale = math.sqrt(math.fsum((a - mu) ** 2 for a in h) / 32 + 1e-5)
                    h = [
                        (a - mu) / scale * w[227 + k] + w[259 + k]
                        for k, a in enumerate(h)
                    ]
                for a in range(3):
                    yield w[224 + a] + math.fsum(
                        max(0.0, v) * w[128 + k * 3 + a] for k, v in enumerate(h)
                    )


def forecast(w, xs, raw):
    scores = floats(raw, 90)
    reference = tuple(predict(w, xs))
    errors = [abs(a - b) for a, b in zip(reference, scores, strict=True)]
    require(
        all(e <= 1e-4 * (1 + abs(b)) for e, b in zip(errors, scores, strict=True)),
        "wrong deployed scores",
    )
    choices = d.e.panel.policy(scores)
    disagreements = sum(
        a != b for a, b in zip(choices, d.e.panel.policy(reference), strict=True)
    )
    return scores, max(errors), disagreements


def counts(ends, t, i):
    clock = PERIODS[i]
    boundaries = sorted(day for day in set(dates(ends[0]) + dates(ends[1])) if day <= t)
    # A copy at a transaction boundary cannot satisfy a later transaction.
    reuse = sum(step % clock == 0 and step not in boundaries for step in range(1, t))
    return len(boundaries), t // clock, (t - reuse if i >= 4 else 0)


def inspect(task, req, sample, costs, self_test=False):
    require(
        sample["self_test"] is self_test and sample["audited"] is req["witness"],
        "audit mode",
    )
    xs = replay(task, req, sample)
    times = req["ends"]
    snapshots = sorted(set(dates(times[0]) + dates(times[1])))
    require(costs["sampling"] > 0 and costs["initialization"] > 0, "setup timing")
    for id, arm, timers in zip(
        req["order"], sample["arms"], costs["arms"], strict=True
    ):
        name = ARMS[id]
        require(arm["id"] == timers["id"] == id, "arm order")
        require((timers["audit"] > 0) == req["witness"], "audit clock")
        losses = floats(arm["losses"], times[1])
        require(min(losses) >= 0, "negative loss")
        n = 291 if id in (1, 3, 5) else 227
        if name == "MD":
            require(
                [day for day, _ in arm["samples"]] == snapshots, "wrong sample dates"
            )
            samples = {day: floats(v, 227) for day, v in arm["samples"]}
        else:
            require(not arm["samples"], "unplanned reference costs")
        for stop, (t, win, ns) in enumerate(
            zip(times, arm["windows"], timers["windows"], strict=True)
        ):
            require(
                t == win["t"]
                and counts(times, t, id)
                == (win["groups"], win["copies"], win["selectors"]),
                "transaction clocks",
            )
            for k in (
                "setup",
                "prepare",
                "train",
                "snapshot",
                "infer",
            ):
                require(type(ns[k]) is int and ns[k] > 0, "missing timing or bytes")
            for k in ("restart", "bytes"):
                require(
                    type(ns[k]) is int and (ns[k] > 0 if stop == 0 else ns[k] == 0),
                    "restart record",
                )
            for k in ("average", "u_setup", "u_snapshot", "u_infer"):
                require(
                    type(ns[k]) is int and (ns[k] > 0 if name == "MD" else ns[k] == 0),
                    "reference timing",
                )
            w = floats(win["w"], n)
            target = floats(win["target"], n)
            if n == 291:
                require(
                    w[227:259] != (1.0,) * 32 and w[259:] != (0.0,) * 32,
                    "inactive affine parameters",
                )
            if t % PERIODS[id] == 0:
                require(target == w, "boundary weights")
            yield (
                stop,
                name,
                forecast(w, xs, win["values"]),
                math.fsum(losses[:t]) / t,
                ns,
            )
            if name == "MD":
                require(samples[t] == w, "reference endpoint")
                u, values = win["u"]
                expected = average([samples[x] for x in dates(t)], 0)
                require(floats(u, 227) == expected, "wrong uniform reference")
                yield stop, "U", forecast(expected, xs, values), None, ns
            else:
                require(win["u"] is None, "unexpected comparator")
