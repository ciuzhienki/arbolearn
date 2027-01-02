"""Count decisions once and group their two budgets before estimating uncertainty."""

from collections import defaultdict
from math import sqrt
from statistics import fmean, median, variance

from plan import BUDGETS, PANELS, RULES, TASKS, TRIALS, check

PRIMARY = ("Plain", "Clock")


def total(rows, field):
    return sum(getattr(r, field) for r in rows)


def work(rows):
    decisions, shocks = total(rows, "choices"), total(rows, "shocks")
    logical = total(rows, "logical_choices") + total(rows, "logical_shocks")
    skipped = logical - decisions - shocks
    return {
        "requests": total(rows, "requests"),
        "packets": total(rows, "packets"),
        "multi": total(rows, "multi"),
        "decisions": decisions,
        "shocks": shocks,
        "logical": logical,
        "skipped": skipped,
        "saving": skipped / logical,
        "hits": total(rows, "hits"),
        "roots_hit": sum(r.hits > 0 for r in rows),
        "peak": max(r.peak for r in rows),
    }


def measures(sample, key, rule):
    live, fixed, regret, payoff = [], [], [], []
    for _, _, result, label in sample:
        r = result["live", rule]
        live.append(r)
        fixed.append(result["fixed", rule])
        regret.append(label.loss(r.pick) / label.scale)
        payoff.append(label.actions[r.pick] / label.scale)
    key = dict(key, rule=rule, n=len(sample))
    med = sum(median(r.times) for r in live)
    return (
        dict(
            key,
            visits=sum(j.budget for _, j, _, _ in sample),
            payoff=fmean(payoff),
            regret=fmean(regret),
            optimal=regret.count(0),
            **work(live),
            median_sum_ns=med,
            ns_per_request=med / total(live, "requests"),
            five_ns=sum(sum(r.times) for r in live),
            audit_ns=total(live, "check_ns"),
        ),
        dict(key, **work(fixed), fixed_ns=total(fixed, "check_ns")),
    )


def bands(obs):
    # Observations are (numerator, denominator), equally many budgets per input.
    # Constant denominator 1 gives a paired difference instead of a time ratio.
    scale = fmean(d for _, _, _, d in obs)
    value = fmean(n for _, _, n, _ in obs) / scale
    results = []
    squared = 0.0
    for panel in PANELS:
        by_input = defaultdict(list)
        subset = []
        for p, i, n, d in obs:
            if p == panel:
                by_input[i].append((n - value * d) / scale)
                subset.append((n, d))
        check(
            len(by_input) == TRIALS and len({len(v) for v in by_input.values()}) == 1,
            "panel units",
        )
        results.append(sum(s[0] for s in subset) / sum(s[1] for s in subset))
        squared += variance([fmean(v) for v in by_input.values()]) / TRIALS
    se = sqrt(squared) / len(PANELS)
    return (*results, value, value - 1.96 * se, value + 1.96 * se)


def comparison(sample, key, reference, first="Join"):
    gains, clock, units = [], [], []
    wins = losses = harms = reverse = 0
    for p, j, result, label in sample:
        left, right = (result["live", m] for m in (first, reference))
        change = label.gain(left.pick, right.pick)
        gains.append((p, j.index, change / label.scale, 1))
        clock.append((p, j.index, median(left.times), median(right.times)))
        wins += change > 0
        losses += change < 0
        harms += -20 * change > label.scale
        reverse += 20 * change > label.scale
        units.append((change / label.scale, p, j.index, j.budget))
    a, b, mean, low, high = bands(gains)
    ta, tb, ratio, lo, hi = bands(clock)
    worst, panel, index, budget = min(units)
    return dict(
        key,
        first=first,
        reference=reference,
        n=len(gains),
        a=a,
        b=b,
        delta=mean,
        low=low,
        high=high,
        wins=wins,
        ties=len(gains) - wins - losses,
        losses=losses,
        harm=harms,
        reverse=reverse,
        worst=worst,
        minimum=f"{panel}/{index}/{budget}" if worst < 0 else "-",
        time_a=ta,
        time_b=tb,
        time_ratio=ratio,
        time_low=lo,
        time_high=hi,
    )


def gates(task, reference, live, fixed, paired):
    j, r, m = (live[x] for x in ("Join", reference, "Map"))
    f = fixed["Join"]
    check(
        fixed["Map"]["logical"] == f["logical"] and fixed["Map"]["skipped"] == 0,
        "physical baseline",
    )
    both = paired["both", reference]
    worst = min(paired[k, reference]["delta"] for k in BUDGETS)
    minimum = min(both["a"], both["b"])
    requests = j["requests"] <= r["requests"]
    eligible = worst >= -0.01
    severe = 50 * both["harm"] <= both["n"]
    pooled = requests and eligible and severe
    step = 20 * f["skipped"] >= f["logical"]
    payoff_floor = minimum >= -0.002
    payoff_gain = minimum >= 0.005
    speed = 20 * j["median_sum_ns"] <= 19 * r["median_sum_ns"]
    equal = j["median_sum_ns"] <= r["median_sum_ns"]
    per_row = j["ns_per_request"] <= r["ns_per_request"]
    direct = j["median_sum_ns"] < m["median_sum_ns"]
    return {
        "task": task,
        "reference": reference,
        "delta_requests": j["requests"] - r["requests"],
        "min_budget": worst,
        "harm": both["harm"],
        "request_pass": requests,
        "budget_pass": eligible,
        "harm_pass": severe,
        "saving": f["saving"],
        "step_pass": step,
        "min_panel": minimum,
        "floor_pass": payoff_floor,
        "gain_pass": payoff_gain,
        "time_ref": both["time_ratio"],
        "time_row": j["ns_per_request"] / r["ns_per_request"],
        "time_map": j["median_sum_ns"] / m["median_sum_ns"],
        "time_faster": speed,
        "time_equal_or_less": equal,
        "time_per_row_pass": per_row,
        "time_map_pass": direct,
        "savings_route": pooled
        and step
        and payoff_floor
        and speed
        and per_row
        and direct,
        "quality_route": pooled and payoff_gain and equal,
    }


def panels(data, labels):
    tables = {k: [] for k in ("live", "fixed", "pairs", "gates")}
    for task in TASKS:
        paired = {}
        for budget in (*BUDGETS, "both"):
            sample = [
                (p, j, r, labels[p, task, j.index])
                for (p, j), r in data.items()
                if j.task == task and budget in (j.budget, "both")
            ]
            check(
                len(sample) == len(PANELS) * TRIALS * (2 if budget == "both" else 1),
                "decision count",
            )
            key = {"task": task, "budget": budget}
            live, fixed = {}, {}
            for name in RULES:
                live[name], fixed[name] = measures(sample, key, name)
                tables["live"].append(live[name])
                tables["fixed"].append(fixed[name])
            for ref in RULES[:-1]:
                paired[budget, ref] = comparison(sample, key, ref)
                tables["pairs"].append(paired[budget, ref])
            # Equal actions make Map useful for timing alone.
            for ref in PRIMARY:
                tables["pairs"].append(comparison(sample, key, ref, "Map"))
        for ref in PRIMARY:
            tables["gates"].append(gates(task, ref, live, fixed, paired))
    return tables


def bill(data, smoke, times):
    for p in ("test", *PANELS):
        sample = [
            (j, rows)
            for (panel, j), rows in (smoke if p == "test" else data).items()
            if p == panel
        ]
        live = [r["live", rule] for j, r in sample for rule in RULES]
        fixed = [r["fixed", rule] for j, r in sample for rule in RULES]
        visits = sum(j.budget for j, _ in sample) * len(RULES)
        counts = {}
        for name, rows, repeats in (
            ("five", live, 5),
            ("audit", live, 1),
            ("fixed", fixed, 1),
        ):
            steps = work(rows)
            counts[name + "_requests"] = steps["requests"] * repeats
            counts[name + "_logical"] = steps["logical"] * repeats
            counts[name + "_physical"] = (steps["logical"] - steps["skipped"]) * repeats
        rejects = {}
        for t in TASKS:
            attempts = [j.attempt for j, _ in sample if j.task == t]
            rejects[t.lower() + "_rejected"] = (
                0 if p == "test" else max(attempts) + 1 - TRIALS
            )
        yield dict(
            panel=p,
            jobs=len(sample),
            **rejects,
            five_visits=5 * visits,
            audit_visits=visits,
            **counts,
            five_ns=sum(sum(r.times) for r in live),
            audit_ns=total(live, "check_ns"),
            fixed_ns=total(fixed, "check_ns"),
            **times[p],
        )
