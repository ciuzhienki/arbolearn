"""Compare exact endgame returns on the paired, locked search panels."""

from statistics import fmean

from bounds import clock, interval, lower, upper
from guard import alias_rows, coverage
from records import CELLS, GRID, SHORT, TEST, effective, require, table


def both(panels):
    first, second = panels
    return first + second


def metrics(boards, cell, code):
    plays = [r.play(cell, code) for r in boards]
    ref = [r.play(cell, "T16") for r in boards]
    best = [max(r.labels.values()) for r in boards]
    n = len(boards)
    delta = [x.value - y.value for x, y in zip(plays, ref, strict=True)]
    paid = [coverage(x) for x in plays]
    if code == "Z":
        require(not any(v is not None for v in paid), "zero coverage")
        detail = ("-",) * 5
    else:
        missed = sum(b - v for b, v in zip(best, paid, strict=True))
        within = sum(v - x.value for v, x in zip(paid, plays, strict=True))
        detail = (
            fmean(x.width for x in plays),
            sum(b == v for b, v in zip(best, paid, strict=True)),
            missed / n,
            within / n,
            sum(x.unvisited for x in plays),
        )
    mean = fmean(x.value for x in plays)
    return (
        n,
        mean,
        fmean(best) - mean,
        sum(x.value == v for x, v in zip(plays, best, strict=True)),
        *detail,
        sum(x.solved for x in plays),
        *interval(delta),
        sum(d < 0 for d in delta),
        delta.count(-2),
        delta.count(2),
        fmean(x.visits for x in plays),
        fmean(x.rows for x in plays),
        fmean(x.rows for x in plays) if code not in ("F", "Z") else 0,
        fmean(x.steps for x in plays),
        fmean(x.extra for x in plays),
        fmean(x.menu_ns for x in plays),
        fmean(x.ns for x in plays),
    )


HEADER = (
    "n mean regret optimal width covered missed within unvisited solved "
    "gain lo95 hi95 down severe reverse visits rows calls steps extra prior_ns ns"
)


def components(groups):
    paired = [groups[p][:SHORT] for p in TEST]
    short = both(paired)
    rows = []
    for cell in CELLS:
        for code in (*GRID, "F", "Z"):
            rows.append((*cell, code, *metrics(short, cell, code)))
    prior = [
        [r.play((1, 32), "Z").value - r.play((0, 32), "Z").value for r in arm]
        for arm in paired
    ]
    gain = both(prior)
    evidence = (*map(fmean, prior), lower(gain, 20))
    return {
        "grid.tsv": table("prior budget method " + HEADER, rows),
        "prior.tsv": table(
            "n a b lower95 mean lo95 hi95 stronger",
            [(len(gain), *evidence, *interval(gain), min(evidence) > 0)],
        ),
    }


def harm(pairs):
    d = [x.value - y.value for x, y in pairs]
    n = len(d)
    actions = sum(x.action != y.action for x, y in pairs)
    changed = n - d.count(0)
    k = d.count(-2)
    limits = tuple(upper(k, count) for count in (n, actions, changed))
    return (
        n,
        actions,
        changed,
        sum(i > 0 for i in d),
        sum(i < 0 for i in d),
        d.count(2),
        k,
        min(d),
        *limits,
        all(v != "-" and v < 0.05 for v in limits),
    )


def budget(pairs):
    def totals(xs):
        return (
            sum(x.visits for x in xs),
            sum(x.rows for x in xs),
            sum(x.steps + x.extra for x in xs),
            sum(x.ns for x in xs),
        )

    def ratio(rows):
        return sum(x.ns for x, _ in rows) / sum(y.ns for _, y in rows)

    x, y = (totals(xs) for xs in zip(*pairs, strict=True))
    ok = all(100 * a <= 102 * b for a, b in zip(x[:3], y[:3], strict=True))
    return (
        *x,
        *y,
        *[a / b for a, b in zip(x, y, strict=True)],
        ratio(pairs[:SHORT]),
        ratio(pairs[SHORT:]) if len(pairs) > SHORT else "-",
        ok,
    )


def gains(paired_by_cell):
    # Form one bounded observation per board, including the overall comparison.
    by_panel = [
        [fmean(x.value - y.value for x, y in row) for row in zip(*samples, strict=True)]
        for samples in zip(*paired_by_cell, strict=True)
    ]
    d = both(by_panel)
    a, b, bound = (*map(fmean, by_panel), lower(d))
    return (len(d), a, b, *interval(d), min(d), bound, min(a, b, bound))


def summary(groups, plans, active, fresh):
    result = components(groups)
    costs, safety, clocks, effects, gates, cases, matrix = ([] for _ in range(7))
    for name, choices in plans.items():
        boards = [groups[p] if name in active else groups[p][:SHORT] for p in TEST]
        combined = {"T16": [], "F": []}
        risks, quality, savings, cells = [], [], [], []
        for cell, method in choices.items():
            target = f"{cell[0]}.{cell[1]}"
            ident = effective(method, 11, cell[1]) == "T16"
            picks = [[r.play(cell, method) for r in arm] for arm in boards]
            for code in dict.fromkeys((method, "T16", "F")):
                matrix.append((name, target, code, *metrics(both(boards), cell, code)))
            for base, data in combined.items():
                data.append(
                    [
                        [(x, r.play(cell, base)) for x, r in zip(xs, rs, strict=True)]
                        for xs, rs in zip(picks, boards, strict=True)
                    ]
                )
            arms = combined["T16"][-1]
            risk = harm(both(arms))
            if ident:
                require(all(x == y for arm in arms for x, y in arm), "alias")
            risks.append(ident or risk[-1])
            safety.append((name, target, "both", *risk, ident))
            cheap = True
            for p, pairs in zip(TEST, arms, strict=True):
                usage = budget(pairs)
                costs.append((name, target, p, *usage))
                cheap &= usage[-1]
                safety.append((name, target, p, *harm(pairs), ident))
                for sign in (1, -1):
                    i, (x, y) = min(
                        enumerate(pairs),
                        key=lambda r: sign * (r[1][0].value - r[1][1].value),
                    )
                    cases.append(
                        (
                            name,
                            target,
                            p,
                            "min" if sign > 0 else "max",
                            i,
                            method,
                            x.action,
                            x.value,
                            y.action,
                            y.value,
                            x.value - y.value,
                        )
                    )
            high, fast = (clock(arms, ratio) for ratio in (105, 95))
            clocks.append((name, target, *high, *fast))
            quality.append(cheap and high[-1])
            savings.append(cheap and fast[-1])
        require(tuple(choices) == CELLS, "cell order")
        for i, target in enumerate([*(f"{p}.{b}" for p, b in CELLS), "Overall"]):
            broad = target == "Overall"
            gain, flat = [
                gains(series if broad else [series[i]]) for series in combined.values()
            ]
            effects.append((name, target, *gain, *flat[1:]))
            margin = min(gain[-1], flat[-1])
            safe = all(risks) if broad else risks[i]
            if broad:
                margin = min(margin, *cells)
            cells.append(margin)
            quality_gain = gain[-1] > 0 and margin > -0.01
            cheap_gain = margin > -0.01
            a = all(quality) if broad else quality[i]
            b = all(savings) if broad else savings[i]
            eligible = name in active and fresh and safe
            gates.append(
                (
                    name,
                    target,
                    name in active,
                    fresh,
                    safe,
                    quality_gain,
                    a,
                    eligible and quality_gain and a,
                    cheap_gain,
                    b,
                    eligible and cheap_gain and b,
                )
            )
    result["aliases.tsv"] = alias_rows(plans, active)
    result["measured.tsv"] = table("policy target method " + HEADER, matrix)
    result["cost.tsv"] = table(
        "policy target panel visits rows moves ns ref_visits ref_rows ref_moves ref_ns "
        "visits_ratio rows_ratio moves_ratio ns_ratio grid_ns_ratio tail_ns_ratio work_ok",
        costs,
    )
    result["clock.tsv"] = table(
        "policy target high_a high_b high_l8 high_l16 high_ok "
        "fast_a fast_b fast_l8 fast_l16 fast_ok",
        clocks,
    )
    result["harm.tsv"] = table(
        "policy target panel boards actions payoffs up down reverse severe worst "
        "upper_all upper_actions upper_payoffs passes identical",
        safety,
    )
    result["paired.tsv"] = table(
        "policy target n a b gain lo95 hi95 worst lower min "
        "f_a f_b f_gain f_lo95 f_hi95 f_worst f_lower f_min",
        effects,
    )
    result["gates.tsv"] = table(
        "policy target extended fresh safe gain high_cost quality retained low_cost saving",
        gates,
    )
    result["cases.tsv"] = table(
        "policy target panel endpoint board method action payoff ref_action ref_payoff delta",
        cases,
    )
    return result
