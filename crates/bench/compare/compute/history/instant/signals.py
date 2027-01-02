"""Independent checks for every replay and backup and each saved model."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "lag"))
import evidence as ev
from evidence import dates, f32, floats
from targets import BUDGETS, CLOCKS, d, require


def clipped(task, data, t, q, frozen):
    """Use w(t) and its replacement to reconstruct training at update t+1."""
    mask = 0
    actions = d.e.panel.policy(q)
    outcomes = data["outcomes"][t]
    for i, a in enumerate(data["visible"]):
        y = (outcomes >> i) & 1
        if task == "throughput":
            reward = (
                0.16 * a
                - 0.06 * (a == 2)
                + 0.20 * (i % 2)
                - (1 - y) * (0.25 + 0.25 * (i // 2 % 3))
            )
        else:
            reward = y - 0.18 * a
        label = f32(reward)
        if i % 6 < 4:
            j = i - i % 2 + 2 + y
            label = f32(label + f32(f32(0.95) * frozen[3 * j + actions[j]]))
        mask |= (abs(f32(q[3 * i + a] - label)) > 1) << i
    return mask


def trace(task, data, arm, j, xs):
    rows = arm["trace"]
    require(
        [r[0] for r in rows]
        == sorted({0, 14, 21, 28, 35, 42, *dates(336), *dates(672)}),
        "witness dates",
    )
    state = {t: floats(w, 227) for t, w, _ in rows}
    period = (1, 7, 14, 28, 14)[j % 5]
    ev.next_picks(arm, state, xs, data["outcomes"])
    for t, _, target in rows:
        q = tuple(ev.forecast(state[t], xs))
        if period == 1:
            require(target == [], "immediate with target")
            frozen = q
        else:
            base = 0 if j % 5 == 4 and t < 28 else t - t % period
            expected = state[base]
            require(floats(target, 227) == expected, "target mismatch")
            frozen = tuple(ev.forecast(expected, xs))
        if t < 672:
            require(
                arm["clipped"][t] == clipped(task, data, t, q, frozen), "witness slope"
            )
    return state


def counts(arm, j, observed):
    require(len(arm["clipped"]) == 672 and len(arm["windows"]) == 2, "windows")
    total = 0
    for t, (code, known) in enumerate(zip(arm["picks"], observed, strict=True), 1):
        total += sum(a != v for a, v in zip(ev.decode(code), known, strict=True))
        if t in BUDGETS:
            entry = arm["windows"][BUDGETS.index(t)]
            copies = (0, t // 7, t // 14, t // 28, t // 14 - 1)[j % 5]
            require(
                entry["end"] == t
                and entry["outside"] == total
                and entry["copies"] == copies,
                "backup count",
            )
    peak = objective = 0.0
    for w, base in zip(arm["windows"], ev.losses(arm), strict=True):
        t = w["end"]
        masks = arm["clipped"][:t]
        require(all(type(c) is int and 0 <= c < 2**30 for c in masks), "residual masks")
        current = ev.scalar(w["objective"])
        norm = ev.scalar(w["peak_gradient"])
        require(current >= objective and norm >= peak and norm > 0, "cost trajectory")
        require(current >= ev.scalar(w["huber"]), "objective below Huber")
        if j < 5 or not any(masks):
            require(w["huber"] == w["objective"], "unexpected objective")
        objective, peak = current, norm
        hits = sum(v.bit_count() for v in masks)
        yield (*base, current / t, norm, hits, hits / (t * 30), int(hits > 0))


def inspect(task, args, raw, training):
    arms = raw["arms"]
    require(len(arms) == 10, "missing fit")
    xs = d.e.Job(task, 0, False, args["seeds"]).support
    observed = ev.replay(task, xs, args, raw["data"])
    online = []
    for j, arm in enumerate(arms):
        for t, sample in zip(BUDGETS, counts(arm, j, observed), strict=True):
            training[task, t, CLOCKS[j]].append(sample)
        if args["witness"]:
            state = trace(task, raw["data"], arm, j, xs)
            if j:
                require(state[0] == online[0][0], "initial model")
            online.append(state)
        else:
            require(arm["trace"] == [], "extra trace")
        if j >= 5:
            prior = arms[j - 5]
            split = next((k for k, c in enumerate(prior["clipped"]) if c), 672)
            for field in ("picks", "clipped"):
                require(
                    prior[field][: split + 1] == arm[field][: split + 1],
                    "premature objective difference",
                )
            if online:
                require(
                    all(w == online[j - 5][t] for t, w in state.items() if t <= split),
                    "premature gradient difference",
                )
    for b, t in enumerate(BUDGETS):
        streams = [iter(a["windows"][b]["predictions"]) for a in arms]
        rows = []
        seen = {}
        for arm, rule in args["recipe"][b]:
            q = floats(next(streams[arm]), 90)
            require(seen.setdefault((arm, rule), q) == q, "duplicate readout")
            if online:
                path = [online[arm][date] for date in dates(t)]
                require(
                    q == tuple(ev.forecast(ev.average(path, rule), xs)),
                    "scalar prediction",
                )
            rows.append((d.e.panel.policy(q), q))
        require(all(next(s, None) is None for s in streams), "extra predictions")
        rows.extend((bytes(a), None) for a in raw["data"]["plans"][b])
        yield t, xs, rows
