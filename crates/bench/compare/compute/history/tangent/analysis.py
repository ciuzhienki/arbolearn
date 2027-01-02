"""Choose Adam once per task and architecture. Price a fresh search separately from reuse."""

import math
import statistics as st

from schedule import (
    DESIGNS,
    FIRST,
    LIMIT,
    STOPS,
    G,
    decode,
    policy,
    require,
    settings,
    solve,
    truth,
)


def cost(row, design, step, key):
    n = step // 2
    data = sum(row.sampling[:n])
    if key is None:
        count, solve_time, query = row.charge[step]
        return data, count, 0, solve_time, data + count + solve_time, query
    if design == "small":
        data += sum(row.shuffle[:n])
    code, read = key
    fit = row.fits[design][code]
    prep = row.init[design] + fit.init
    updates, mean, *_ = fit.clocks[step]
    if read == "L":
        mean = 0
    export, infer = fit.inference[step, read]
    return (
        data,
        prep + updates,
        mean,
        export,
        data + prep + updates + mean + export,
        infer,
    )


def training(rows, step, key):
    return st.median(cost(r, "main", step, key)[4] for r in rows)


def budget(rows, stop, key):
    # The averaging readout has an export cost at every requested date. Use update-time
    # prefixes for matching because unrequested intermediate exports were never queried.
    def elapsed(r, t, setting):
        number, read = setting
        f = r.fits["main"][number]
        update, mean, *_ = f.clocks[t]
        return (
            sum(r.sampling[: t // 2])
            + r.init["main"]
            + f.init
            + update
            + (mean if read == "M" else 0)
        )

    entries = []
    for setting in ((0, "M"), key):
        entries.append(
            {
                t: st.median(elapsed(r, t, setting) for r in rows)
                for t in range(6, stop + 1, 6)
            }
        )
    cap = min(e[stop] for e in entries)
    u, a = [max((k for k in e if e[k] <= cap), default=0) for e in entries]
    return cap, u, a


def bill(rows):
    train = export = infer = 0
    for row in rows:
        for code, f in row.fits["main"].items():
            if code < FIRST:
                continue
            train += f.init + sum(f.clocks[768][:2])
            for t in STOPS:
                for r in "LM":
                    x, y = f.inference[t, r]
                    export += x
                    infer += y
    return train, export, infer


def calibrate(task, rows, out, original):
    chosen = {}
    for design in DESIGNS:
        scores = {}
        for code in range(FIRST, LIMIT):
            for read in "LM":
                scores[code, read] = st.fmean(
                    solve(r.labels, r.fits[design][code].pred[t, read])[0]
                    for r in rows
                    for t in STOPS
                )
        top = max(scores.values())
        best = min(k for k, v in scores.items() if v >= top - 1e-10)
        chosen[design] = best
        for k, v in scores.items():
            code, read = k
            out["selection"].append(
                (
                    task,
                    design,
                    code,
                    *decode(code),
                    read,
                    v,
                    int(k == best),
                    int(k == G[task]),
                )
            )
    windows = {}
    for t in STOPS:
        cap, u, a = budget(rows, t, chosen["main"])
        if original:
            cap, u, a = original[t]
        require(all(0 <= j <= t and j % 6 == 0 for j in [u, a]), "prefixes")
        windows[t] = (u, a)
        out["windows"].append((task, t, cap, u, a))
    return chosen, windows


def price(task, rows, selected, budget_parts, out):
    search, export, infer = budget_parts
    u, a, g = (training(rows, 768, key) for key in ((0, "M"), selected, G[task]))
    excess = u - a
    horizon = search / excess if excess > 0 else "unbounded"
    out["price"].append(
        (
            task,
            selected == G[task],
            u,
            a,
            g,
            u / a,
            u / g,
            search,
            export,
            infer,
            horizon,
            1000 * u,
            1000 * a + search,
            1000 * g,
            1000 * 69120,
            12 * (69120 + 8640),
            int(u <= 1.3 * a),
            int(u <= 1.3 * g),
            int(1000 * u < 1000 * a + search),
        )
    )
    return u <= 1.3 * min(a, g) and 1000 * u < 1000 * a + search


def estimates(row, design, key, t):
    if key is None:
        return row.planner[t]
    return row.fits[design][key[0]].pred[t, key[1]]


def scores(task, design, rows, keys, dates, basis, stop, out):
    result = {}
    for name, t in dates.items():
        key = keys[name]
        columns = zip(*(cost(r, design, t, key) for r in rows))
        work = 0 if key is None else t * (6 if design == "small" else 1)
        out["costs"].append(
            (
                task,
                design,
                basis,
                stop,
                name,
                t,
                t * 90,
                work,
                *(st.median(c) for c in columns),
            )
        )
        q = [estimates(r, design, key, t) for r in rows]
        for region in ("inside", "shift", "seeds"):
            data = truth(task, region)
            metrics = [policy(v, data) for v in q]
            result[region, name] = [v[0] for v in metrics]
            out["policies"].append(
                (
                    task,
                    design,
                    basis,
                    stop,
                    region,
                    name,
                    t,
                    *(st.fmean(c) for c in zip(*metrics)),
                )
            )
    return result


def summarize(d):
    return (
        st.fmean(d),
        st.stdev(d) / math.sqrt(len(d)),
        sum(x < -1e-10 for x in d),
        sum(x <= -0.025 for x in d),
        sum(x >= 0.025 for x in d),
        min(d),
        max(d),
    )


def contrast(task, design, control, basis, stop, region, results, out):
    d = [
        x - y
        for x, y in zip(results[region, "UM"], results[region, control], strict=True)
    ]
    out["contrasts"].append((task, design, basis, stop, region, control, *summarize(d)))
    return d


def pair(d1, d2):
    pairs = list(zip(d1, d2, strict=True))
    mean, se, *_ = summarize([(a + b) / 2 for a, b in pairs])
    severe = sum(min(x) <= -0.025 for x in pairs)
    reverse = sum(max(x) >= 0.025 for x in pairs)
    early, late = st.fmean(d1), st.fmean(d2)
    good = mean >= -0.0005 and min(early, late) >= -0.002 and severe <= 2
    return early, late, mean, se, severe, reverse, min(d1 + d2), int(good)


def gaps(rows, design, t, read):
    forecasts = [r.fits[design][0].pred[t, read] for r in rows]
    gap = []
    for i in range(30):
        if i % 6 < 2:
            continue
        qs = [q[3 * i : 3 * i + 3] for q in forecasts]
        gap.append(st.fmean(map(max, qs)) - max(st.fmean(c) for c in zip(*qs)))
    require(len(gap) == 20 and min(gap) >= -1e-12, "maximum gap")
    return st.fmean(gap)


def screen(task, rows, decisions, search, out):
    chosen, windows = decisions
    timed = []
    passed = []
    for design in DESIGNS:
        controls = settings(task, chosen[design])
        controls["P"] = None
        paired = {}
        for t in STOPS:
            schedules = {"sample": dict.fromkeys(controls, t)}
            if design == "small":
                schedules["steps"] = dict.fromkeys(controls, t // 6)
            if design == "main":
                u, a = windows[t]
                if u and a:
                    schedules["time"] = {"UM": u, "A": a}
                terms = [r.split[t][1] for r in rows]
                out["groups"].append((task, t, *(st.fmean(z) for z in zip(*terms))))
            for basis, dates in schedules.items():
                values = scores(task, design, rows, controls, dates, basis, t, out)
                for name in dates:
                    if name == "UM":
                        continue
                    for region in ("inside", "shift"):
                        d = contrast(task, design, name, basis, t, region, values, out)
                        paired[basis, t, region, name] = d
                        if basis == "time" and region == "inside":
                            timed.append(st.fmean(d))
            for name in ("UM", "H", "K"):
                code = controls[name][0]
                counts, peak, denied = zip(
                    *(r.fits[design][code].clocks[t][2:] for r in rows)
                )
                mean_gaps = (
                    [gaps(rows, design, t, k) for k in "LM"]
                    if name == "UM"
                    else ["", ""]
                )
                out["rates"].append(
                    (
                        task,
                        design,
                        t,
                        name,
                        sum(counts),
                        sum(denied),
                        sum(x > 0 for x in denied),
                        max(denied),
                        max(peak),
                        *mean_gaps,
                    )
                )
        for name in controls:
            if name == "UM":
                continue
            for region in ("inside", "shift"):
                result = pair(*(paired["sample", t, region, name] for t in STOPS))
                required = (
                    design == "main" and region == "inside" and name in ("A", "G", "K")
                )
                if required:
                    passed.append(result[-1])
                out["paired"].append(
                    (task, design, region, name, int(required), *result)
                )
    primary = chosen["main"]
    resources = price(task, rows, primary, search, out)
    time_mean = st.fmean(timed) if len(timed) == 2 else ""
    timing = len(timed) == 2 and time_mean >= -0.002
    require(len(passed) == 3, "primary contrasts")
    out["decision"].append(
        (
            task,
            3 - int(primary == G[task]),
            sum(passed),
            time_mean,
            int(timing),
            int(resources),
            int(all(passed) and timing and resources),
        )
    )
