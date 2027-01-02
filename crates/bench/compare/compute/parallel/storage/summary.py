"""Compact paired estimates, reference gaps, failures, and work counts."""

import math
from statistics import median

from oracle import DEN, RATES, STEPS, allocation, bound, labels
from panel import CELLS, STAGES, require


def table(rows):
    names = tuple(rows[0])

    def field(x):
        return f"{x:.10g}" if isinstance(x, float) else str(x)

    lines = ["\t".join(names)]
    for row in rows:
        require(row.keys() == rows[0].keys(), "summary shape")
        lines.append("\t".join(field(row[k]) for k in names))
    return ("\n".join(lines) + "\n").encode()


def recourse():
    data = labels()
    b = bound(data)
    counts = allocation(data)
    trials = sum(counts)
    require(b == 1687 and trials == STAGES["validation"], "planning bound")
    rows = []
    for q in RATES:
        cases = [r for (_, k), r in data.items() if k == q]
        cost = optimal = agree = 0
        for row in cases:
            lo = min(x.cost for x in row)
            free = min(x.recourse for x in row)
            cost += lo
            optimal += free
            agree += any((x.cost, x.recourse) == (lo, free) for x in row)
        n = len(cases)
        require(n == 2048, "state coverage")
        rows.append(
            {
                "q": q,
                "states": n,
                "fixed_cost": cost / (n * DEN),
                "optimal_cost": optimal / (n * DEN),
                "gap": (cost - optimal) / (n * DEN),
                "agree": agree,
                "B": b,
                "single_minimum": (b + 1) * math.expm1(math.log(480) / n),
                "repeated_minimum": trials
                * 128
                / n
                * math.expm1(math.log(480) / trials),
                "branches": n * STEPS * 8,
            }
        )
    return table(rows)


def outcome(rows, m):
    scores = [x.score(m) for x in rows]
    mass = sum(x.weight for x in rows)
    unit = DEN * mass
    r = [x.regret(m) for x in rows]

    def total(values):
        return sum(x.weight * y for x, y in zip(rows, values, strict=True))

    return {
        "n": len(rows),
        "cost": total(y.cost for y in scores) / unit,
        "regret": total(r) / unit,
        "direct_gain": (total(x.regret("Direct") for x in rows) - total(r)) / unit,
        "recourse_regret": total(x.score(m).recourse - x.optimum for x in rows) / unit,
        "rank": 1
        + total(sum(y.cost < x.score(m).cost for y in x.labels) for x in rows) / mass,
        "best": r.count(0),
        "best_rate": total(z == 0 for z in r) / mass,
        "severe": sum(z >= 32 * DEN for z in r),
        "severe_rate": total(z >= 32 * DEN for z in r) / mass,
        "worst": max(r) / DEN,
        **{
            field: total(getattr(y, field) for y in scores) / unit
            for field in ("shortfall", "repeat", "spike", "tail")
        },
    }


def cost(rows, m):
    plays = [x.decisions[m] for x in rows]
    total = sum(p.calls for p in plays)
    ns = sum(p.ns for p in plays)
    return {
        "n": len(plays),
        "steps": total,
        "policies": sum(p.policies for p in plays),
        "ticket_words": sum(p.words for p in plays),
        "nodes": sum(p.nodes for p in plays),
        "traversals": sum(p.traversals for p in plays),
        "coverage": min(len(p.visits) for p in plays),
        "spikes": sum(p.spikes for p in plays),
        "first_hour": sum(p.early for p in plays),
        "failures": sum(p.failures for p in plays),
        "spike_failures": sum(p.hits for p in plays),
        "timed_ns": ns if ns else "NA",
        "median_us": median(p.ns for p in plays) / 1000 if ns else "NA",
        "steps_s": total * 1e9 / ns if ns else "NA",
        "decisions_s": len(plays) * 1e9 / ns if ns else "NA",
    }


def exposures(rows, m):
    groups = {"early": [], "later": [], "none": []}
    for x in rows:
        p = x.decisions[m]
        groups["early" if p.early else "later" if p.spikes else "none"].append(
            x.regret(m)
        )
    for key, r in groups.items():
        yield {
            "spike": key,
            "n": len(r),
            "regret": sum(r) / (DEN * len(r)) if r else "NA",
            "severe": sum(y >= 32 * DEN for y in r),
        }


def worst(rows, m, ref):
    def loss(x):
        return x.regret(m) - x.regret(ref)

    x = max(rows, key=loss)
    t, b, g, w = x.case.state
    return {
        "block": x.case.index,
        "t": t,
        "b": b,
        "g": g,
        "w": w,
        "method": m,
        "ref": ref,
        "action": x.decisions[m].action,
        "control": x.decisions[ref].action,
        "best": next(i for i, y in enumerate(x.labels) if y.cost == x.best),
        "loss": loss(x) / DEN,
        "shortfall_change": (x.score(m).shortfall - x.score(ref).shortfall) / DEN,
        "tail_change": (x.score(m).tail - x.score(ref).tail) / DEN,
    }


def export(stages):
    screens, quality, work, observed, failures, runs = [], [], [], [], [], []
    seen = set()
    for stage, cells, results, meta in stages:
        states = {x.case.state for rows in cells.values() for x in rows}
        runs.append(
            {
                "stage": stage,
                "blocks": STAGES[stage],
                "states": len(states),
                "overlap": len(seen & states),
                **{
                    key: meta[key]
                    for key in (
                        "elapsed_ns",
                        "cpu_ns",
                        "worker_ns",
                        "rss_kib",
                        "system",
                        "arch",
                        "python",
                    )
                },
            }
        )
        seen.update(states)
        for cell in CELLS:
            if cell not in cells:
                continue
            rows = cells[cell]
            head = {"stage": stage, "cell": cell}
            for m in sorted(rows[0].decisions):
                base = {**head, "method": m}
                work.append({**base, **cost(rows, m)})
                for q in RATES:
                    subset = [x for x in rows if x.case.q == q]
                    quality.append({**base, "q": q, **outcome(subset, m)})
                    if m != "Direct":
                        observed.extend(
                            {**base, "q": q, **s} for s in exposures(subset, m)
                        )
            for (k, slot), info in results.items():
                if k != cell:
                    continue
                group = slot == "primary"
                passed = all(
                    r["screen"] == "pass"
                    for (j, s), r in results.items()
                    if j == k and (s == "primary") == group
                )
                key = {**head, "slot": slot}
                screens.append(
                    {**key, **info, "family": "pass" if passed else "closed"}
                )
                for q in RATES:
                    subset = [x for x in rows if x.case.q == q]
                    failures.append(
                        {**key, "q": q, **worst(subset, info["method"], info["ref"])}
                    )
    return {
        "screen.tsv": table(screens),
        "outcomes.tsv": table(quality),
        "cost.tsv": table(work),
        "exposure.tsv": table(observed),
        "cases.tsv": table(failures),
        "runs.tsv": table(runs),
        "recourse.tsv": recourse(),
    }
