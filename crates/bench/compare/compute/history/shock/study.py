"""Separate frequencies, order within a block and the total effect of using shared draws."""

import math
import statistics as st

from outcomes import (
    ARMS,
    CODES,
    DATES,
    ROWS,
    STATES,
    best,
    decode,
    exact,
    require,
    solve,
    terminal,
)

PRIMARY = 0.05 / 8
Z = st.NormalDist().inv_cdf(1 - PRIMARY)
ROLES = "GXAP"
PAIRS = ("CI", "SI", "CS", "BF", "CF")


def winner(scores, mean=False):
    keys = [k for k in scores if not mean or k[1] == "M"]
    top = max(scores[k] for k in keys)
    return min(k for k in keys if scores[k] >= top - 1e-10)


def calibrate(task, histories, labels, tables):
    scores = {}
    for arm in ARMS:
        scores[arm] = {}
        for code in CODES:
            for read in "LM":
                values = [
                    solve(task, counts, rows[arm].values[t, code, read])[0]
                    for rows, counts in zip(histories, labels, strict=True)
                    for t in DATES
                ]
                scores[arm][code, read] = st.fmean(values)
    picks = {a: winner(s) for a, s in scores.items()}
    picks.update(G=winner(scores["I"], True), X=winner(scores["C"], True))
    for arm in ARMS:
        for (code, label), score in scores[arm].items():
            key = code, label
            tables["selection"].append(
                (
                    task,
                    arm,
                    code,
                    *decode(code),
                    label,
                    score,
                    int(key == picks[arm]),
                    int(key == picks["G"]),
                    int(key == picks["X"]),
                )
            )
    return picks, scores


def key(picks, arm, role):
    if role == "P":
        return None, "P"
    return picks[arm if role == "A" else role]


def policy(task, region, forecast):
    freq = exact(region == "shift")
    opt, truth = solve(task, freq)
    value, _ = solve(task, freq, forecast)
    errors = []
    hit = match = gaps = 0
    for i in STATES:
        a = best(forecast, i)
        k, b = 3 * i, best(truth, i)
        diff = truth[k + b] - truth[k + a]
        errors.append(diff)
        hit += int(diff <= 1e-10)
        for x, y in ((0, 1), (0, 2), (1, 2)):
            d = truth[k + x] - truth[k + y]
            f = forecast[k + x] - forecast[k + y]
            gaps += abs(d - f)
            match += int((d >= 0) == (f >= 0))
    return value, opt - value, st.fmean(errors), hit / 32, match / 96, gaps / 96


def sign(wins, losses):
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def upper(k, n, alpha=0.05 / 4):
    require(0 <= k <= n and n > 0, "risks")
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(62):
        p = (lo + hi) / 2
        cdf = math.fsum(
            math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1)
        )
        if cdf < alpha:
            hi = p
        else:
            lo = p
    return hi


def assess(d):
    wins = sum(x > 1e-10 for x in d)
    losses = sum(x < -1e-10 for x in d)
    prob = sign(wins, losses)
    avg = st.fmean(d)
    se = st.stdev(d) / math.sqrt(len(d))
    lower = avg - Z * se if se else min(0.0, avg)
    ok = prob <= PRIMARY and avg >= 0.0005 and lower > 0.0
    return (
        avg,
        se,
        lower,
        wins,
        len(d) - wins - losses,
        losses,
        prob,
        min(d),
        max(d),
        sum(x <= -0.025 for x in d),
        sum(x >= 0.025 for x in d),
        int(ok),
    )


def risk(a, b):
    joined = list(zip(a, b, strict=True))
    bad = sum(min(x) <= -0.025 for x in joined)
    good = sum(max(x) >= 0.025 for x in joined)
    return bad, good, upper(bad, len(joined))


def cost(row, t, model):
    charge = row.charge[t, *model]
    parts = (*row.draw[t], *charge)
    return (*parts[:-1], sum(parts[:-1]), parts[-1])


def screen(task, histories, plan, tables):
    picks, scores = plan
    scores_by_policy = {}
    totals = {}
    for role in ROLES:
        for arm in ARMS:
            model = key(picks, arm, role)
            rows = [row[arm] for row in histories]
            for stop in DATES:
                clocks = zip(*(cost(r, stop, model) for r in rows), strict=True)
                charges = tuple(st.median(x) for x in clocks)
                totals[role, arm, stop] = charges[-2]
                tables["costs"].append((task, role, arm, stop, ROWS * stop, *charges))
                for region in ("nominal", "shift"):
                    metrics = [
                        policy(task, region, r.values[stop, *model]) for r in rows
                    ]
                    means = [st.fmean(xs) for xs in zip(*metrics, strict=True)]
                    tables["policies"].append((task, role, arm, stop, region, *means))
                    scores_by_policy[role, arm, stop, region] = [m[0] for m in metrics]
            if role != "P":
                base = scores[arm][model]
                fresh = st.fmean(
                    x for t in DATES for x in scores_by_policy[role, arm, t, "nominal"]
                )
                tables["change"].append(
                    (task, role, arm, *model, base, fresh, base - fresh)
                )
    passed = 0
    quality = rare = balanced = timing = True
    for t in DATES:
        ratio = totals["A", "C", t] / totals["A", "I", t]
        timing &= ratio <= 1.2
        tables["price"].append(
            (
                task,
                t,
                totals["A", "C", t],
                totals["A", "I", t],
                ratio,
                int(ratio <= 1.2),
            )
        )
    for role in ROLES:
        for pair in PAIRS:
            for region in ("nominal", "shift"):
                first, control = pair
                main = role in "GA" and pair == "CI" and region == "nominal"
                check = role == "A" and pair == "CF" and region == "nominal"
                deltas = []
                for t in DATES:
                    candidate = scores_by_policy[role, first, t, region]
                    reference = scores_by_policy[role, control, t, region]
                    d = [x - y for x, y in zip(candidate, reference, strict=True)]
                    deltas.append(d)
                    stats = assess(d)
                    tables["contrasts"].append(
                        (task, role, pair, region, t, int(main), *stats)
                    )
                    if main:
                        passed += stats[-1]
                        quality &= bool(stats[-1])
                    if check:
                        balanced &= stats[0] >= -0.001
                data = risk(*deltas)
                tables["risks"].append((task, role, pair, region, int(main), *data))
                if main:
                    rare &= data[0] <= 2
                if check:
                    balanced &= data[0] <= 2
    tables["variance"].extend(terminal(task))
    flags = (quality, rare, balanced, timing)
    tables["decision"].append((task, passed, *map(int, flags), int(all(flags))))
