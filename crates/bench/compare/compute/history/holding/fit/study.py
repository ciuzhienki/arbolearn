"""Compare the opportunity for each sample size and price the full selection grids."""

import statistics as st
from math import sqrt

from bank import ARMS, BUDGETS, ENDS, EPS, HISTORIES, RATES, endpoints, ends, require

PRIMARY = ("P", "F", "F+", "Ft", "D2", "S")
LEVEL = 0.01
DROP = 0.05


def scale():
    floor, top = endpoints()
    return top - floor


def planner_results(plans, rounds, stats):
    uniform, top = endpoints()
    active = []
    for n in BUDGETS:
        records = plans[n]
        require(len(records) == HISTORIES, "bank size")
        value = st.fmean(x.reward for x in records)
        delta = (top - value) / scale()
        if delta > LEVEL:
            active.append(n)
        stats["opportunity"].append(
            (
                n,
                len(records),
                44 * n,
                uniform,
                top,
                value,
                delta,
                st.fmean(rounds[n]),
                int(n in active),
            )
        )
        describe(n, 0, "P", "P", records, stats)
    return active


def describe(n, task, role, key, records, stats):
    top = endpoints()[1]
    x = [r.reward for r in records]
    regret = [(top - y) / scale() for y in x]
    stats["policies"].append(
        (
            n,
            task,
            role,
            key,
            st.fmean(x),
            st.stdev(x) / sqrt(len(x)),
            st.fmean(regret),
            max(regret),
            min(x),
            sum(v >= DROP for v in regret),
        )
    )
    timing = [
        st.median(y)
        for y in zip(
            *[(r.setup, r.fit, r.avg, r.export, r.query, r.total) for r in records],
            strict=True,
        )
    ]
    stats["costs"].append((n, task, role, key, *timing))


def tags(key):
    method, rate, read, mult = key
    return f"{method}.{rate}.{read}.{mult}"


def pick(scores):
    best = max(scores.values())

    def rank(k):
        method, rate, read, mult = k
        return mult, ARMS.index(method), rate, read

    return min((k for k, r in scores.items() if r >= best - EPS), key=rank)


def subset(histories, key, t):
    method, rate, read, mult = key
    return [h[method, rate, t * mult // 4, read] for h in histories]


def one_length(candidates, models, t):
    scores = {
        k: st.fmean(r.reward for r in subset(models, k, t))
        for k in candidates
        if k[0] in ARMS[:4]
    }
    return pick(scores)


def omit(candidates, models, held):
    keep = models[:held] + models[held + 1 :]
    scores = {
        k: st.fmean(r.reward for t in ENDS for r in subset(keep, k, t))
        for k in candidates
        if k[0] == "G"
    }
    return pick(scores)


def select(n, models, stats):
    candidates = {}
    fixed = {}
    for method in ARMS:
        for rate in range(3):
            for read in "LU":
                for mult in (3, 4, 5, 6) if method in ARMS[:4] else (4,):
                    k = (method, rate, read, mult)
                    candidates[k] = st.fmean(
                        r.reward for t in ENDS for r in subset(models, k, t)
                    )
        fixed[method] = pick(
            {k: v for k, v in candidates.items() if k[0] == method and k[3] == 4}
        )
    fixed["F"] = pick(
        {k: v for k, v in candidates.items() if k[0] in ARMS[:4] and k[3] == 4}
    )
    fixed["F+"] = pick({k: v for k, v in candidates.items() if k[0] in ARMS[:4]})
    individual = {t: one_length(candidates, models, t) for t in ENDS}
    omitted = [omit(candidates, models, i) for i in range(len(models))]
    for k, v in candidates.items():
        method, rate, read, mult = k
        stats["selection"].append(
            (
                n,
                tags(k),
                method,
                RATES[rate],
                read,
                mult / 4,
                v,
                int(fixed[method] == k),
                int(fixed["F"] == k),
                int(fixed["F+"] == k),
                *(int(individual[t] == k) for t in ENDS),
                omitted.count(k),
            )
        )
    return fixed, individual, omitted


def accounting(n, models, stats):
    for method in ARMS:
        t = max(ends(method))
        jobs = [h[method, i, t, "U"] for h in models for i in range(3)]
        items = [item for h in models for k, item in h.items() if k[0] == method]
        steps = len(jobs) * t
        exposures = steps * 44 * (n if method == "I" else 1)
        copies = (t - 1) // int(method[1:]) + 1 if method.startswith("H") else 0
        stats["ledger"].append(
            (
                n,
                method,
                len(jobs),
                steps,
                44 * steps,
                exposures,
                copies * len(jobs),
                sum(v.clips for v in jobs),
                min(v.low for v in jobs),
                max(v.high for v in jobs),
                len(items),
                sum(v.fit for v in jobs),
                sum(v.avg for v in items),
                sum(v.export + v.query for v in items),
            )
        )


def differences(left, right):
    return [(x.reward - y.reward) / scale() for x, y in zip(left, right, strict=True)]


def compare(n, stop, role, d, stats):
    mean = st.fmean(d)
    stats["paired"].append(
        (
            n,
            stop,
            role,
            len(d),
            mean,
            st.stdev(d) / sqrt(len(d)),
            min(d),
            max(d),
            sum(v > EPS for v in d),
            sum(abs(v) <= EPS for v in d),
            sum(v < -EPS for v in d),
            sum(v <= -DROP for v in d),
            sum(v >= DROP for v in d),
        )
    )
    return mean


def criteria(values):
    quality = all(
        st.fmean(v) > (LEVEL if t == ENDS[0] else -LEVEL)
        for (t, _), v in values.items()
    )
    worst = [min(row) for row in zip(*values.values(), strict=True)]
    severe = sum(x <= -DROP for x in worst)
    return quality, min(worst), severe, severe <= 1 and min(worst) >= -0.1


def assess(n, models, baseline, stats):
    fixed, individual, omitted = select(n, models, stats)
    accounting(n, models, stats)
    trials = {}
    funded = True
    for t in ENDS:
        arms = {"P": baseline}
        for role, k in {**fixed, "Ft": individual[t]}.items():
            arms[role] = subset(models, k, t)
            describe(n, t, role, tags(k), arms[role], stats)
        for role, r in arms.items():
            if role == "G":
                continue
            v = differences(arms["G"], r)
            compare(n, t, role, v, stats)
            if role in PRIMARY:
                trials[t, role] = v
        held = [subset([h], k, t)[0] for k, h in zip(omitted, models, strict=True)]
        describe(n, t, "held", "varies", held, stats)
        trials[t, "held"] = differences(held, baseline)
        compare(n, t, "held-P", trials[t, "held"], stats)
        g = st.median(x.total for x in arms["G"])
        p = st.median(x.total for x in baseline)
        stats["direct"].append((n, t, g, p, g / p))
        for key in ARMS[:4]:
            method, rate, read, _ = fixed[key]
            extra = subset(models, (method, rate, read, 6), t)
            c = st.median(x.total for x in extra)
            stats["allowance"].append((n, t, key, t * 3 // 2, g, c, g / c, int(c >= g)))
            funded = funded and c >= g
    quality, low, harm, safe = criteria(trials)
    stats["decision"].append(
        (
            n,
            1,
            int(quality),
            low,
            harm,
            int(safe),
            int(funded),
            int(quality and safe and funded),
        )
    )


def summarize(records, plans, stats):
    for n in BUDGETS:
        if n in records:
            assess(n, records[n], plans[n], stats)
        else:
            stats["decision"].append((n, 0, "-", "-", "-", "-", "-", 0))
