"""Predeclared selection, return contrasts and time matching."""

import math
import statistics as st

from design import (
    STOPS,
    choose,
    fraction,
    match,
    oracle,
    require,
    solve,
    specifics,
    split_ratio,
    training,
)


def calibrate(task, rows, tables, original):
    scores = {}
    for code in range(2, 18):
        for read in "LM":
            scores[code, read] = st.fmean(
                solve(r.labels, r.values[code, t, read])[0] for r in rows for t in STOPS
            )
    picks = choose(scores)
    for key, value in scores.items():
        within = "square" if key[0] < 10 else "huber"
        flags = tuple(int(key == picks[k]) for k in ["A", within, "last", "matched"])
        tables["selection"].append((task, *specifics(key), value, *flags))
    fraction_value = fraction(rows)
    require(0 <= fraction_value <= 1.0, "fixed shrinkage")
    tables["calibration"].append(
        (task, repr(fraction_value), "".join(map(str, picks["A"])))
    )
    windows = {}
    for stop in STOPS:
        cap, *steps = match(rows, stop, picks)
        if original:
            cap, *steps = original[task, stop]
        require(
            len(steps) == 3 and all(t % 12 == 0 and 0 <= t <= stop for t in steps),
            "timing prefix",
        )
        tables["windows"].append((task, stop, cap, *steps))
        if all(steps):
            windows[stop] = dict(zip("SUA", steps, strict=True))
    return picks, fraction_value, windows


def quantile(values, p):
    return sorted(values)[math.ceil(p * len(values)) - 1]


def signals(panel, task, rows, tables):
    for number, name in [(0, "S"), (1, "U"), (18, "F")]:
        if number not in rows[0].report:
            continue
        for t in STOPS:
            steps = [v for r in rows for v in r.report[number][:t]]
            d, norm2, c, rate, tiny = zip(*steps)
            move = max(math.sqrt(x) * y for x, y in zip(norm2, rate))
            ratio = [
                eta * z / g if g and z else 0.0 for g, z, eta in zip(norm2, c, rate)
            ]
            if name == "S":
                ratio = [split_ratio(v) for v in steps]
            tables["signals"].append(
                (
                    panel,
                    task,
                    name,
                    t,
                    len(steps),
                    sum(x <= 0 for x in d),
                    c.count(0.0),
                    int(sum(tiny)),
                    min((z for z in c if z > 0), default=0.0),
                    quantile(rate, 0.5),
                    quantile(rate, 0.95),
                    max(rate),
                    move,
                    st.fmean(ratio),
                    quantile(ratio, 0.5),
                    quantile(ratio, 0.95),
                )
            )


def paired(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def error(differences):
    return st.stdev(differences) / math.sqrt(len(differences))


def gate(early, late):
    pooled = [(x + y) / 2 for x, y in zip(early, late, strict=True)]
    severe = [(x <= -0.025, y <= -0.025) for x, y in zip(early, late, strict=True)]
    either = sum(x or y for x, y in severe)
    both = sum(x and y for x, y in severe)
    a, b, m, se = st.fmean(early), st.fmean(late), st.fmean(pooled), error(pooled)
    gain = m > 0.0005 and min(a, b) >= -0.0005
    return (
        a,
        b,
        m,
        se,
        m / se if se else "",
        both,
        either,
        min(early + late),
        int(gain),
        int(either <= 2),
        int(gain and either <= 2),
    )


def aggregate(task, rows, choices, windows, tables):
    panel = {}
    for stop in STOPS:
        schedules = {"draws": dict.fromkeys([*choices, "P"], stop)}
        if stop in windows:
            schedules["time"] = windows[stop]
        for basis, schedule in schedules.items():
            scores = {}
            for name, t in schedule.items():
                if name == "P":
                    estimates = [r.planner[t] for r in rows]
                else:
                    key = choices[name]
                    lookup = (key[0], t, key[1])
                    estimates = [r.values[lookup] for r in rows]
                    medians = tuple(
                        st.median(nums)
                        for nums in zip(*(training(r, t, key) for r in rows))
                    )
                    tables["costs"].append(
                        (
                            task,
                            basis,
                            stop,
                            name,
                            t,
                            180 * t,
                            *medians,
                            st.median(r.inference[lookup] for r in rows),
                        )
                    )
                for region in ("inside", "seeds"):
                    data = [
                        oracle.score(q, oracle.table(task, region)) for q in estimates
                    ]
                    stable = [
                        math.fsum(
                            oracle.start_values(v.actions, oracle.table(task, region))
                        )
                        / len(v.actions)
                        for v in data
                    ]
                    columns = [st.fmean(stable)] + [
                        st.fmean(getattr(v, k) for v in data)
                        for k in ("regret", "optimal", "agreement", "error")
                    ]
                    tables["policies"].append(
                        (task, basis, stop, name, t, region, len(rows), *columns)
                    )
                    if region == "inside":
                        scores[name] = stable
            pairs = [("S", k) for k in scores if k != "S"]
            if basis == "draws":
                pairs.extend([("SM", k) for k in ["UM", "S", "A"]])
            for method, control in pairs:
                d = paired(scores[method], scores[control])
                tables["contrasts"].append(
                    (
                        task,
                        basis,
                        stop,
                        method,
                        control,
                        len(rows),
                        st.fmean(d),
                        error(d),
                        sum(v < -1e-10 for v in d),
                        sum(v <= -0.025 for v in d),
                        min(d),
                    )
                )
                if basis == "draws" and method == "S":
                    panel[control, stop] = d
    for name in [*choices, "P"]:
        if name != "S":
            tables["screen"].append(
                (task, name, *gate(*(panel[name, t] for t in STOPS)))
            )


def decide(tasks, tables):
    counts = []
    for task in tasks:
        results = {row[1]: row[-1] for row in tables["screen"][1:] if row[0] == task}
        n = results["U"] + results["A"]
        counts.append(n)
        tables["decision"].append((task, 2, n, int(n == 2)))
    tables["decision"].append(("both", 4, sum(counts), int(sum(counts) == 4)))
