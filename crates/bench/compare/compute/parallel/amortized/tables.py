"""Compute descriptive contrasts from the verified transcript, including every price trial."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import sqrt
from statistics import mean, median, stdev

from check import STOPS, Row, ordering, require
from panels import OLD, RULES, name
from prices import UNIT, take


def value(x):
    if isinstance(x, (float, F)):
        return format(float(x), ".9g")
    return str(x)


def render(tables):
    for key, rows in tables.items():
        header = tuple(rows[0])
        require(all(tuple(r) == header for r in rows), "columns")
        text = ["\t".join(header), *("\t".join(map(value, r.values())) for r in rows)]
        yield key + ".tsv", "\n".join(text) + "\n"


def expansion(plans):
    count = tests = leaves = greedy = comparisons = 0
    for plan in plans:
        _, _, steps, sort = ordering(plan)
        greedy += steps
        comparisons += sort
        front = [plan.capacity]
        count += 1
        for row in plan.stages[: len(plan.stages) // 2]:
            tests += len(front) * len(row)
            front = [v for b in front for _, c in row if min(v := take(b, c)) >= 0]
            count += len(front)
        leaves += len(front)
    return count, tests, leaves, greedy, comparisons


def fit_rows(tables, phase, plans, data, clocks, results):
    entries = sum(len(row) for plan in plans for row in plan.stages)
    nodes, checks, available, greedy, compares = expansion(
        plans if phase == "half" else ()
    )
    for j, rule in enumerate(RULES):
        code = (22 if phase == "fit" else 25) + j
        pick = results[rule]
        k = pick["index"]
        if rule == "G":
            grid, end = [k // 81, k // 9 % 9, k % 9], 8
        elif rule == "P":
            grid, end = [k], 728
        else:
            grid, end = list(divmod(k, 27)), 26
        any_end = sum(x in (0, end) for x in grid)
        front = [r[code][0] for r in data if r[code][0] >= 0]
        # Each revised candidate builds both suffixes in a single pass over the rows.
        tables["fit"].append(
            {
                "stage": phase,
                "rule": rule,
                "index": k,
                "numerator": ",".join(map(str, grid)),
                "denominator": {"G": 4, "P": 91, "F": 13}[rule],
                "endpoints": any_end,
                "normalized": F(pick["loss"]),
                "cuts": F(pick["cut"]),
                "ties": pick["objective_ties"],
                "final_ties": pick["final_ties"],
                "fits": len(data),
                "active": sum(front),
                "empty": front.count(0),
                "candidates": len(data) * 729,
                "feature_items": entries,
                "score_items": entries * 729,
                "score_terms": entries * 729 * (2 if front else 1),
                "initial_suffix": entries if front else 0,
                "greedy": greedy,
                "comparisons": compares,
                "nodes": nodes,
                "checks": checks,
                "available": available,
                "prefix_tests": sum(front) * 729,
                "worker_ns": sum(r[code][0] for r in clocks),
            }
        )


def hull(plan):
    """Count positive edges by supporting straight lines, once per distinct slope."""
    count = 0
    for row in plan.stages:
        for j in range(2):
            slopes = set()
            for (x, a), (y, b) in combinations(row, 2):
                if a[j] == b[j]:
                    continue
                slope = F(x - y, a[j] - b[j])
                if slope > 0 and all(
                    r - slope * c[j] <= x - slope * a[j] for r, c in row
                ):
                    slopes.add(slope)
            count += len(slopes)
    return count


def cells(tables, phase, plans, records):
    for group in range(2):
        subset = plans[group::2]
        n = len(subset[0].stages)
        items = sum(len(row) for p in subset for row in p.stages)
        scale = [r.root // UNIT for r in records["Zero", 0][0][group::2]]
        truth = records["Exact", 0][0][group::2]
        for (rule, stop), (rows, nanos) in records.items():
            part = rows[group::2]
            times = nanos[group::2]
            regret = [o.gain - r.gain for o, r in zip(truth, part, strict=True)]
            rel = [F(d, o.gain) for o, d in zip(truth, regret, strict=True) if o.gain]
            meta = {"stage": phase, "length": n, "rule": rule, "budget": stop or "full"}
            tables["quality"].append(
                {
                    **meta,
                    "cases": len(part),
                    "gain": mean(r.gain for r in part),
                    "regret": mean(F(d, x) for d, x in zip(regret, scale, strict=True)),
                    "positive": len(rel),
                    "relative": mean(rel) if rel else "-",
                    "hits": regret.count(0),
                    "canonical": sum(
                        r.path == o.path for r, o in zip(part, truth, strict=True)
                    ),
                    "proof": sum(r.gain == r.upper for r in part),
                    "done": sum(r.pending == 0 for r in part),
                    "gap": mean(
                        F(r.upper - r.gain, x) for r, x in zip(part, scale, strict=True)
                    ),
                    "mean_ns": mean(times),
                    "median_ns": median(times),
                }
            )
            sums = {
                k: sum(getattr(r, k) for r in part)
                for k in (
                    "entered",
                    "cuts",
                    "leaves",
                    "pending",
                    "checks",
                    "failed",
                    "greedy",
                    "comparisons",
                    "hits",
                    "trials",
                )
            }
            axis = rule == "Axis"
            cols = 0 if rule == "Exact" else 1 if rule == "Zero" else 3 if axis else 2
            tables["work"].append(
                {
                    **meta,
                    **sums,
                    "max_stack": max(x.peak for x in part),
                    "feature_items": items if cols == 2 else 0,
                    "trial_items": sum(
                        x.trials * len(p.stages[0]) * n
                        for x, p in zip(part, subset, strict=True)
                    ),
                    "axis_items": 2 * (items - n * len(subset)) if axis else 0,
                    "sorted_segments": sum(map(hull, subset)) if axis else 0,
                    "suffix_items": items if cols else 0,
                    "suffix_scores": cols * items,
                    "lookups": cols * sums["entered"],
                    "frontier_lookups": cols * sums["pending"],
                }
            )


def contrast(a, b, scale, clock):
    # Each pair has a common prefix and resource fractions. Estimate variation across seeds only.
    x, y = (
        (a[1], b[1])
        if clock
        else ([r.entered for r in a[0]], [r.entered for r in b[0]])
    )
    ratio = [F(i, j) for i, j in zip(x, y, strict=True)]
    effects = [1 - (i + j) / 2 for i, j in zip(ratio[::2], ratio[1::2], strict=True)]
    losses = [F(c.gain - r.gain, s) for r, c, s in zip(a[0], b[0], scale, strict=True)]
    return {
        "saving": mean(effects),
        "se": stdev(effects) / sqrt(len(effects)),
        "first": mean(effects[:8]),
        "second": mean(effects[8:]),
        "worst": min(effects),
        "short": 1 - mean(ratio[::2]),
        "long": 1 - mean(ratio[1::2]),
        "total_ratio": F(sum(x), sum(y)),
        "median_ratio": 1 - median(effects),
        "declines": sum(x > 0 for x in losses),
        "severe": sum(x >= F(1, 20) for x in losses),
        "worst_loss": max(0, max(losses)),
    }


def screen(tables, phase, plans, rows, clocks, origin):
    records = {}
    for code in sorted(rows[0]):
        slot = code - 22 if code >= 28 else code
        stop = 0 if code == 21 else STOPS[slot % 3]
        records[name(code), stop] = (
            [Row(*r[code]) for r in rows],
            [median(t[code]) for t in clocks],
        )
    cells(tables, phase, plans, records)
    scale = [r.root // UNIT for r in records["Zero", 0][0]]
    if phase == "revisit":
        for old in (*OLD, "G0"):
            for b in STOPS:
                records[old, b] = origin[old[0], b]
    for (control, stop), baseline in records.items():
        if control == "G":
            continue
        for metric in ("wall", "pops"):
            if metric == "pops" and control == "Exact":
                continue
            if phase == "revisit" and control.endswith("0") and metric == "wall":
                continue
            tables["contrasts"].append(
                {
                    "stage": phase,
                    "budget": stop or "full",
                    "control": control,
                    "metric": metric,
                    **contrast(records["G", stop], baseline, scale, metric == "wall"),
                }
            )
    return records if phase == "develop" else origin


def new_tables():
    return defaultdict(list)
